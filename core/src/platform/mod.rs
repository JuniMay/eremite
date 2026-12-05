//! Platform adapters for macOS and `aarch64` execution.

/// Cooperative `aarch64` stack context switching.
pub mod context;
/// Image decoding and encoding via ImageIO, CoreGraphics, libjpeg-turbo, and libwebp.
pub mod image;
/// macOS unified-memory file-cache floor and releasable incompressible guard pool.
pub mod memory_policy;
/// macOS kernel page counters, pressure levels, footprint, and GPU driver queries.
pub mod system_memory;
/// Background task dispatch, parallel loops, task groups, and one-shot events.
pub mod threads;
