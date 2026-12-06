//! Metal 4.1 GPU kernel and hardware integration tests for `eremite-core`.
//!
//! Run sequentially on real Apple silicon hardware via:
//! `cargo test --release --locked -p eremite-core --features engine --test gpu -- --ignored --test-threads=1`

mod core_ops;
mod deepseek;
mod inkling2;
mod inkling2_mtp;
mod inkling2_vision;
mod lfm3;
mod minimax_h3;
mod minimax_h3_dit;
mod minimax_h3_vae;
mod nemotron;
mod nemotron_audio;
mod qwen4;
