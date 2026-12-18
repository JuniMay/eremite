//! Limits shared by the engine, command line and server. A model can
//! impose a tighter limit for its checkpoint or kernels.

/// Largest context supported by the engine and its lookup index.
pub const MAX_CONTEXT_TOKENS: i32 = 1 << 20;
/// Maximum number of proposed tokens per verification pass.
pub const MAX_DRAFT_CEILING: u8 = 15;
/// Verification includes the current token followed by the proposals.
pub const MAX_VERIFY_ROWS: usize = 1 + MAX_DRAFT_CEILING as usize;
/// Maximum number of inputs accepted by the CLI chat renderers.
pub const MAX_MEDIA_INPUTS: usize = 16;
/// Maximum configurable model budget or system reserve in GiB.
pub const MAX_MEMORY_GIB: f64 = 1024.0;
/// Minimum GiB kept available to the system.
pub const MIN_RESERVE_GIB: f64 = 2.0;
/// GiB kept available when no system reserve is configured.
pub const DEFAULT_RESERVE_GIB: f64 = 10.0;
