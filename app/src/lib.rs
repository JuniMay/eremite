//! Desktop services shared by the native window and command-line downloads.
#[cfg(target_os = "macos")]
pub mod appkit;
pub mod catalog;
pub mod clients;
pub mod config;
pub mod connection;
pub mod download;
pub mod feed;
#[cfg(target_os = "macos")]
pub mod menu_bar;
pub mod preflight;
pub mod server_run;
pub mod serving;
pub mod text;
