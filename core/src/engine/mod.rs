//! Pure-Rust core engine subsystems: sampling, speculative draft choice,
//! context lookup, KV page tables, checkpoint I/O and formats, state files,
//! cooperative pass scheduling, ICU-backed tokenizer, and weight groups.

/// Adaptive speculative draft-count policy.
pub mod draft_choice;
/// Demand-paged MoE expert cache, priority read-ahead queues, and residency sizing.
pub mod expert_store;
/// GGUF quantized shard discovery and bounds validation.
pub mod gguf;
/// Sector-aligned uncached direct disk I/O and 64-lane row reads.
pub mod io;
/// Copy-on-write paged KV-cache layout and table management.
pub mod kv_pages;
/// Rolling token n-gram lookup for speculative prompt continuation.
pub mod lookup;
/// Foreground mask and chroma-key image matting helpers.
pub mod matte;
/// Multimodal prompt expansion and media span ownership.
pub mod media;
/// Cooperative stackful forward-pass scheduler.
pub mod pass;
/// Lanczos, bilinear, and TorchVision RGB image resampling.
pub mod resample;
/// Public inference runtime, cooperative stream turn scheduler, and statistics.
pub mod runtime;
/// Safetensors header indexing, metadata lookup, and tensor reads.
pub mod safetensors;
/// Greedy NEON, top-k/top-p sampling, and speculative draft verification.
pub mod sampling;
/// Incremental state/snapshot serialization, CRC32C, and SHA-256 identity hashing.
pub mod state_file;
/// Geometric state-buffer capacity growth policy.
pub mod state_growth;
/// BPE tokenizer using `serde_json` and Apple `libicucore`.
pub mod tokenizer;
/// Weight group registration, residency commits, decompression, and loading.
pub mod weights;
