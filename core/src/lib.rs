//! Core library for eremite.
//!
//! By default only [`bytes`], [`limits`], [`traits`], and [`view`] compile (depending only
//! on `serde`) so the desktop app links no GPU or media libraries. Enable the
//! `engine` feature for the inference engine runtime and model backends.

/// Base clock, file reading, JSON parsing, and signal-safe shutdown utilities.
#[cfg(feature = "engine")]
pub mod base;
/// Strongly typed byte counts, row counts, draft ceilings, and token indices.
pub mod bytes;
/// Pure-Rust core engine runtime subsystems.
#[cfg(feature = "engine")]
pub mod engine;
/// Safe Rust wrappers over the Metal 4.1 Objective-C shim.
#[cfg(feature = "engine")]
pub mod gpu;
/// Embedded Metal 4.1 shader library concatenated in deterministic order.
#[cfg(feature = "engine")]
pub mod kernels;
/// Configuration limits shared across entry points.
pub mod limits;
/// Memory accounting, admission control, eviction, and owned host allocations.
#[cfg(feature = "engine")]
pub mod memory;
/// Model family registry, ABI structures, and pure-Rust model implementations.
#[cfg(feature = "engine")]
pub mod model;
/// Platform-specific context switching, image codecs, kernel counters, guard pool, and threads.
#[cfg(feature = "engine")]
pub mod platform;
/// Trait-based model contracts, typestate handles, and RAII proof tokens.
pub mod traits;
/// Safe Rust wrappers over the AVFoundation video and audio shim.
#[cfg(feature = "engine")]
pub mod video;
/// Shared HTTP status, history and session view data.
pub mod view;

/// Shared, read-only tokenizer and conversation decoding.
#[cfg(feature = "saved")]
pub mod decoding;
/// Durable session metadata and token ordering without the inference runtime.
#[cfg(feature = "saved")]
pub mod saved;
