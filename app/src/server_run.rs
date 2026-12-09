//! Running the server from the app: the app starts the server program, which
//! lies next to its own, as a process of its own, with its output in a log
//! file. While the server starts, and after it ended, the app reads the log's
//! last lines from that file.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// What the app knows of the server's run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ServerRun {
    /// The app has not heard from the server yet.
    Unknown,
    /// The server answers.
    Serving,
    /// Nothing listens at the server's address.
    Stopped,
    /// The app started the server; it has not answered yet.
    Starting {
        /// When the app started it.
        since: Instant,
    },
    /// The app asked the server to stop; it still answers.
    Stopping {
        /// Whether the app starts the server again once it stopped.
        then_start: bool,
    },
    /// The server that the app started ended before it answered.
    Failed {
        /// How long after its start it ended.
        after: Duration,
        /// How it ended.
        ending: Ending,
    },
}

/// How a server that the app started ended before it answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    /// It exited with this status.
    Exited(i32),
    /// A signal with this number ended it.
    Signaled(i32),
    /// The app could not start it.
    NotStarted,
}

impl Ending {
    /// Returns how `status`, a process's exit, ended it.
    pub fn of(status: ExitStatus) -> Ending {
        match (status.code(), status.signal()) {
            (Some(code), _) => Ending::Exited(code),
            (None, Some(signal)) => Ending::Signaled(signal),
            (None, None) => Ending::Exited(0),
        }
    }

    /// Returns how it ended, in words: "with exit status 1", "at signal 9" or
    /// "before it started".
    pub fn describe(self) -> String {
        match self {
            Ending::Exited(code) => format!("with exit status {code}"),
            Ending::Signaled(signal) => format!("at signal {signal}"),
            Ending::NotStarted => "before it started".into(),
        }
    }
}

impl ServerRun {
    /// Returns the run after the server answered: serving, unless the app
    /// asked it to stop, which takes a while.
    pub fn answer(self) -> ServerRun {
        match self {
            ServerRun::Stopping { .. } => self,
            _ => ServerRun::Serving,
        }
    }

    /// Returns the run after the app asked the server to stop, and to start
    /// again after when `then_start`: a start that has not answered ends at
    /// once, and a server that answers stops in a while.
    pub fn stop(self, then_start: bool) -> ServerRun {
        match self {
            ServerRun::Starting { .. } => ServerRun::Stopped,
            ServerRun::Serving => ServerRun::Stopping { then_start },
            _ => self,
        }
    }

    /// Returns the run after nothing listened at the server's address.
    /// `ended` is how the server that the app started ended, if it did, and
    /// `now` the time. A stop that asked to start again starts: the caller
    /// sees Starting and starts the server.
    pub fn refuse(self, ended: Option<Ending>, now: Instant) -> ServerRun {
        match self {
            ServerRun::Starting { since } => match ended {
                Some(ending) => ServerRun::Failed {
                    after: now.saturating_duration_since(since),
                    ending,
                },
                None => self,
            },
            ServerRun::Stopping { then_start: true } => ServerRun::Starting { since: now },
            ServerRun::Failed { .. } => self,
            _ => ServerRun::Stopped,
        }
    }
}

/// The name of the server's program, next to the app's.
const SERVER_PROGRAM: &str = "eremite-server";
/// The log file of a server that the app starts, under the home folder: in
/// eremite's own folder.
const DEFAULT_LOG_FILE: &str = ".eremite/server.log";
/// The process group that a started server takes: 0 makes a new group of
/// its own, so that signals to the app's group leave the server running.
const OWN_PROCESS_GROUP: i32 = 0;
/// POSIX SIGTERM signal number used to request a graceful server stop.
const SIGTERM: core::ffi::c_int = 15;
/// Grace period for a starting server to exit on SIGTERM before SIGKILL.
const STARTING_SIGTERM_GRACE: Duration = Duration::from_secs(2);
/// Polling interval while waiting for a starting server to exit after SIGTERM.
const STARTING_POLL_INTERVAL: Duration = Duration::from_millis(20);

unsafe extern "C" {
    /// Sends POSIX signal `sig` to process `pid`.
    fn kill(pid: core::ffi::c_int, sig: core::ffi::c_int) -> core::ffi::c_int;
}

/// Sends SIGTERM to process `pid` so a spawned server can shut down cleanly.
pub fn signal_terminate(pid: u32) {
    if let Ok(raw) = core::ffi::c_int::try_from(pid)
        && raw > 0
    {
        // SAFETY: Sends standard SIGTERM to a child PID spawned by this app.
        unsafe {
            let _ = kill(raw, SIGTERM);
        }
    }
}

/// Terminates a starting server `child` with SIGTERM first so it can clean up
/// any children, falling back to SIGKILL if it does not exit within the grace
/// period.
pub fn stop_starting_child(mut child: Child) {
    signal_terminate(child.id());
    let deadline = Instant::now() + STARTING_SIGTERM_GRACE;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(STARTING_POLL_INTERVAL),
            _ => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Returns the server's program: the one next to the app's own program.
pub fn find_server_program() -> Option<PathBuf> {
    let app = std::env::current_exe().ok()?;
    Some(app.parent()?.join(SERVER_PROGRAM))
}

/// Returns the log file of a server that the app starts: the one that
/// `arguments` name after --log, else server.log in eremite's own folder of
/// state under the home folder.
pub fn find_log_path(arguments: &[String]) -> Option<PathBuf> {
    if let Some(at) = arguments.iter().position(|argument| argument == "--log") {
        return arguments.get(at + 1).map(PathBuf::from);
    }
    std::env::var_os("HOME").map(|home| Path::new(&home).join(DEFAULT_LOG_FILE))
}

/// Starts `program` with the settings file at `settings`, as a process of its
/// own. Its output goes to a new log file at `log`, made with its folder.
/// Returns the process, which the app waits on to learn whether it ended.
pub fn start_server(program: &Path, settings: &Path, log: &Path) -> Result<Child, String> {
    if let Some(folder) = log.parent() {
        std::fs::create_dir_all(folder)
            .map_err(|error| format!("cannot make {}: {error}", folder.display()))?;
    }
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(log)
        .map_err(|error| format!("cannot write {}: {error}", log.display()))?;
    let errors = file
        .try_clone()
        .map_err(|error| format!("cannot write {}: {error}", log.display()))?;
    Command::new(program)
        .arg("--config")
        .arg(settings)
        .stdin(Stdio::null())
        .stdout(file)
        .stderr(errors)
        .process_group(OWN_PROCESS_GROUP)
        .spawn()
        .map_err(|error| format!("cannot start {}: {error}", program.display()))
}

/// Returns the last `count` lines of the log file at `path` that are not
/// empty, the oldest first; none when the file cannot be read.
pub fn read_last_lines(path: &Path, count: usize) -> Vec<String> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let lines: Vec<String> = BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|line| !line.trim().is_empty())
        .collect();
    let first = lines.len().saturating_sub(count);
    lines[first..].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_moves_with_the_servers_answers() {
        let now = Instant::now();
        let later = now + Duration::from_secs(4);
        assert_eq!(ServerRun::Unknown.answer(), ServerRun::Serving);
        assert_eq!(ServerRun::Serving.refuse(None, now), ServerRun::Stopped);
        // a start waits for the server, until its process ends
        let starting = ServerRun::Starting { since: now };
        assert_eq!(starting.refuse(None, later), starting);
        assert_eq!(
            starting.refuse(Some(Ending::Exited(1)), later),
            ServerRun::Failed {
                after: Duration::from_secs(4),
                ending: Ending::Exited(1)
            }
        );
        assert_eq!(starting.answer(), ServerRun::Serving);
        // a stop ends a start that has not answered at once
        assert_eq!(starting.stop(false), ServerRun::Stopped);
        assert_eq!(starting.stop(true), ServerRun::Stopped);
        let stopping = ServerRun::Stopping { then_start: true };
        assert_eq!(ServerRun::Serving.stop(true), stopping);
        // a stop holds while the server answers; a restart starts after it
        let stopping = ServerRun::Stopping { then_start: true };
        assert_eq!(stopping.answer(), stopping);
        assert_eq!(
            stopping.refuse(None, later),
            ServerRun::Starting { since: later }
        );
        let stopping = ServerRun::Stopping { then_start: false };
        assert_eq!(stopping.refuse(None, later), ServerRun::Stopped);
        assert_eq!(Ending::Exited(1).describe(), "with exit status 1");
        assert_eq!(Ending::of(ExitStatus::from_raw(9)), Ending::Signaled(9));
    }

    #[test]
    fn a_started_program_writes_its_output_to_the_log() {
        // echo stands for the server: it prints its arguments, and ends
        let folder =
            std::env::temp_dir().join(format!("eremite-start-test-{}", std::process::id()));
        let log = folder.join("logs").join("server.log");
        let settings = folder.join("server.json");
        let mut child = start_server(Path::new("/bin/echo"), &settings, &log).unwrap();
        let status = child.wait().unwrap();
        let last = read_last_lines(&log, 1);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(Ending::of(status), Ending::Exited(0));
        assert_eq!(last, [format!("--config {}", settings.display())]);
    }

    #[test]
    fn the_log_path_follows_log_and_the_last_lines_skip_empty_ones() {
        let arguments = ["eremite-app".to_string(), "--log".into(), "a.log".into()];
        assert_eq!(find_log_path(&arguments), Some(PathBuf::from("a.log")));
        let home = std::env::var_os("HOME").map(PathBuf::from);
        assert_eq!(
            find_log_path(&["eremite-app".to_string()]),
            home.map(|home| home.join(DEFAULT_LOG_FILE))
        );
        let path = std::env::temp_dir().join(format!("eremite-log-test-{}", std::process::id()));
        std::fs::write(&path, "first\n\nsecond\nthird\n\n").unwrap();
        let last = read_last_lines(&path, 2);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(last, ["second", "third"]);
        assert!(read_last_lines(&path, 2).is_empty(), "no file, no lines");
    }
}
