//! Core library for eremite.
//!
//! By default only [`bytes`], [`traits`], and [`view`] compile (depending only
//! on `serde`) so the desktop app links no GPU or media libraries. Enable the
//! `engine` feature for the inference engine runtime and model backends.

/// Base clock, file reading, JSON parsing, and signal-safe shutdown utilities.
#[cfg(feature = "engine")]
pub mod base;
/// Strongly typed byte counts, row counts, draft ceilings, and token indices.
pub mod bytes;
/// Memory accounting, admission control, eviction, and owned host allocations.
#[cfg(feature = "engine")]
pub mod memory;
/// Platform-specific context switching, kernel counters, and macOS guard pool.
#[cfg(feature = "engine")]
pub mod platform;
/// Trait-based model contracts, typestate handles, and RAII proof tokens.
pub mod traits;
/// Shared status-reading and history-sampling models for the TUI and app.
pub mod view;
