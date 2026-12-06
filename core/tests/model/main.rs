//! Checkpoint-backed integration tests for `eremite-core`.
//!
//! Run one model process at a time with the model's checkpoint environment
//! variable set, for example:
//! `EREMITE_LFM3_MODEL=DIR cargo test --release --locked -p eremite-core --features engine --test model lfm3:: -- --ignored --test-threads=1`

mod common;
mod engine_llm;
mod lfm3;
mod minimax_h3;
mod nemotron;
mod qwen4;
