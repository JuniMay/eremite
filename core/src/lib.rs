//! Core library for eremite.
//!
//! By default only [`bytes`], [`traits`], and [`view`] compile (depending only
//! on `serde`) so the desktop app links no GPU or media libraries. Enable the
//! `engine` feature for the inference engine runtime and model backends.

/// Strongly typed byte counts, row counts, draft ceilings, and token indices.
pub mod bytes;
/// Trait-based model contracts, typestate handles, and RAII proof tokens.
pub mod traits;
/// Shared status-reading and history-sampling models for the TUI and app.
pub mod view;
