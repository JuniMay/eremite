//! The lock of a states folder. A store that closes frees its folder at once,
//! also while child processes start beside it: a child that the server starts
//! holds a copy of every descriptor until it runs its program, the lock file's
//! too. The test starts processes on threads of its own, loads no model, and
//! opens stores in a temporary folder.
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eremite_server::disk::Store;

/// The threads that start processes while the stores open and close. With
/// four, a store that left its lock to the copies of its descriptor found its
/// folder taken in about a quarter of the opens.
const STARTING_THREADS: usize = 4;
/// The rounds of closing a store and opening it again: enough that such a
/// store failed in hundreds of them.
const ROUNDS: usize = 3000;

#[test]
fn a_closed_store_frees_its_folder_while_processes_start() {
    let dir = std::env::temp_dir().join(format!("eremite-store-lock-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let starting = Arc::new(AtomicBool::new(true));
    let threads: Vec<_> = (0..STARTING_THREADS)
        .map(|_| {
            let starting = starting.clone();
            std::thread::spawn(move || {
                while starting.load(Ordering::Relaxed) {
                    let _ = Command::new("/usr/bin/true").status();
                }
            })
        })
        .collect();
    let mut refused = 0;
    for _ in 0..ROUNDS {
        match Store::open(&dir) {
            Ok((store, _)) => drop(store),
            Err(_) => refused += 1,
        }
    }
    starting.store(false, Ordering::Relaxed);
    for thread in threads {
        let _ = thread.join();
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        refused, 0,
        "{refused} of {ROUNDS} opens found the folder taken"
    );
}
