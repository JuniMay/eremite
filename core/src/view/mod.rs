//! Shared data and calculations for the server's HTTP status and the desktop.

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
