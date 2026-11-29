//! The worker's end after a stop. While the worker runs, it holds the lock of
//! its saved states' folder. Once it has ended, the folder is free, so that a
//! new server can take it. The worker starts without models, so the test
//! loads no weights.
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::path::Path;

use eremite_server::{config, worker};

/// Returns whether the lock file at `path` can be locked now. The lock ends
/// as the file closes.
fn can_lock(path: &Path) -> bool {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("the folder's lock file");
    // Safety: the descriptor is the open file's.
    unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0 }
}

#[test]
fn the_states_folder_is_free_once_the_worker_has_ended() {
    let dir = std::env::temp_dir().join(format!("eremite-worker-end-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        worker::start(
            Vec::new(),
            config::Budgets::default(),
            Some(dir.clone()),
            None,
            None,
            worker::ViewOptions::default()
        ),
        "the worker starts"
    );
    let lock = dir.join("lock");
    let held = !can_lock(&lock);
    worker::request_stop();
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(worker::wait_for_end());
    let free = can_lock(&lock);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(held, "the running worker holds the folder");
    assert!(free, "the folder is free once the worker has ended");
}
