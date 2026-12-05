//! Platform-specific runtime modules for Apple silicon / macOS.
//!
//! All raw OS syscalls (Mach VM statistics, `IOKit`, `sysctl`, `mmap`/`munmap`,
//! Grand Central Dispatch memory-pressure sources, and arm64 cooperative stack
//! switching) live here behind narrow, typed Rust interfaces.

/// Cooperative arm64 stack switching for interleaved forward passes.
pub mod context;
/// Layered platform memory policy and macOS incompressible guard pool.
pub mod memory_policy;
/// Kernel VM counter, swap, pressure, process footprint, and GPU driver queries.
pub mod system_memory;
