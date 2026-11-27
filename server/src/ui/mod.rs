//! The terminal UI (tui): the server's status, its requests, its memory and
//! its log, drawn in the terminal with ratatui. What it reads of a model's
//! status, and the samples of its history window, come from the crate
//! eremite-status-view, which the desktop app shares.

pub use eremite_status_view::{samples, status};

pub mod capture;
pub mod draw;
pub mod frame;
pub mod history;
pub mod input;
pub mod llm;
pub mod log;
pub mod memory;
pub mod overview;
pub mod screen;
pub mod terminal;
#[cfg(test)]
mod testing;
pub mod theme;
pub mod tiles;
pub mod view;
