//! MiniMax-H3 multimodal image and video generation family.

/// LoRA adapter loading and activation application helpers.
pub mod lora;
/// Quantization helpers, NVFP4 scale unswizzling, RNG, and cooperative wait hooks.
pub mod quant;
/// Qwen3-VL text encoder for MiniMax-H3 image and video prompts.
pub mod text_encoder;
/// Qwen3-VL vision encoder and multimodal prompt layout helpers.
pub mod vision_encoder;
