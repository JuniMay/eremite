//! MiniMax-H3 multimodal image and video generation family.

/// Stereo 32 kHz audio variational autoencoder.
pub mod audio_vae;
/// Image variational autoencoder and tiled encode/decode planner.
pub mod image_vae;
/// LoRA adapter loading and activation application helpers.
pub mod lora;
/// Quantization helpers, NVFP4 scale unswizzling, RNG, and cooperative wait hooks.
pub mod quant;
/// Qwen3-VL text encoder for MiniMax-H3 image and video prompts.
pub mod text_encoder;
/// Causal 3D video variational autoencoder and temporal chunking planner.
pub mod video_vae;
/// Qwen3-VL vision encoder and multimodal prompt layout helpers.
pub mod vision_encoder;
