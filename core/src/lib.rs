//! Core library for eremite.
//!
//! By default only [`view`] (shared JSON status, history samples, memory tiles,
//! treemap layout, and session trees) is compiled so the desktop app links no
//! GPU or media libraries. Enable the `engine` feature for the inference engine
//! and model families.

pub mod view;
