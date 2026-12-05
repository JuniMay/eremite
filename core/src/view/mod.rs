//! Shared status-reading and history-sampling models used by both the server's
//! terminal UI and the desktop app so both render identical figures from the
//! same `/v1/status` JSON.

/// Memory tiles and size formatting for the unified-memory map.
pub mod memory;
/// Sliding history samples, rate calculations, and chart column scales.
pub mod samples;
/// Message splitting for session transcripts.
pub mod session;
/// Deserialized JSON status snapshots from the server.
pub mod status;
/// Prefix tree construction for active and saved sessions.
pub mod tree;
/// Squarified treemap layout for memory tiles.
pub mod treemap;
