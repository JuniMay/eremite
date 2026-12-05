//! MiniMax-H3 multimodal image and video generation family.

/// Stereo 32 kHz audio variational autoencoder.
pub mod audio_vae;
/// Multimodal DiT transformer denoiser for image and audio-video generation.
pub mod dit;
/// Top-level MiniMax-H3-Image generation and editing model (`minimax_h3_image_ops`).
pub mod image_model;
/// Image variational autoencoder and tiled encode/decode planner.
pub mod image_vae;
/// LoRA adapter loading and activation application helpers.
pub mod lora;
/// Quantization helpers, NVFP4 scale unswizzling, RNG, and cooperative wait hooks.
pub mod quant;
/// Qwen3-VL text encoder for MiniMax-H3 image and video prompts.
pub mod text_encoder;
/// Typed [`crate::traits`] wrappers for MiniMax-H3 image and video generation.
pub mod traits_impl;
/// Top-level MiniMax-H3-Video audio-video generation model (`minimax_h3_video_ops`).
pub mod video_model;
/// Causal 3D video variational autoencoder and temporal chunking planner.
pub mod video_vae;
/// Qwen3-VL vision encoder and multimodal prompt layout helpers.
pub mod vision_encoder;
