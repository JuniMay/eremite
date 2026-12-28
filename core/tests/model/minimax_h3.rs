//! MiniMax-H3 audio/video/image VAE, text encoder, T2I, edit, and video checkpoint tests.
//!
//! Ports `tests/model/minimax_h3_audio_vae.c`, `tests/model/minimax_h3_video_vae.c`,
//! `tests/model/minimax_h3_text_encoder.c`, `tests/model/minimax_h3_image_vae.c`,
//! `tests/model/minimax_h3_t2i.c`, `tests/model/minimax_h3_video.c`, and
//! `tests/model/minimax_h3_edit.c`.

use core::f32::consts::PI as PI_F32;
use core::f64::consts::{PI, TAU};
use core::ffi::{c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use std::fs;

use eremite_core::base::monotonic_seconds;
use eremite_core::engine::resample::image_resize_rgb_lanczos;
use eremite_core::engine::safetensors::tensor_index_get;
use eremite_core::gpu::{Buf, gpu_alloc, gpu_free, gpu_new};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{MemoryAccount, memory_account_init, memory_new, memory_shared};
use eremite_core::model::abi::{
    MinimaxH3VideoOptions, ModelCounters, VideoMediaInput, VideoRequest, VideoResult, VideoStage,
    VideoVariant,
};
use eremite_core::model::minimax_h3::audio_vae::{
    MINIMAX_H3_AUDIO_LATENT_CHANNELS, MINIMAX_H3_AUDIO_LATENT_RATE, MINIMAX_H3_AUDIO_SAMPLE_RATE,
    MINIMAX_H3_AUDIO_STEREO_CHANNELS, minimax_h3_audio_vae_close, minimax_h3_audio_vae_decode,
    minimax_h3_audio_vae_encode, minimax_h3_audio_vae_encoded_frames,
    minimax_h3_audio_vae_encoder_required_bytes, minimax_h3_audio_vae_encoder_resident_bytes,
    minimax_h3_audio_vae_load, minimax_h3_audio_vae_load_encoder, minimax_h3_audio_vae_open,
    minimax_h3_audio_vae_required_bytes, minimax_h3_audio_vae_resident_bytes,
};
use eremite_core::model::minimax_h3::dit::{
    MinimaxH3RefLatent, minimax_h3_dit_close, minimax_h3_dit_load, minimax_h3_dit_open,
    minimax_h3_dit_pdd_steps, minimax_h3_dit_required_bytes, minimax_h3_dit_resident_bytes,
    minimax_h3_dit_sample,
};
use eremite_core::model::minimax_h3::image_vae::{
    MINIMAX_H3_VAE_LATENT_CHANNELS, MINIMAX_H3_VAE_SPATIAL_RATIO, minimax_h3_image_vae_close,
    minimax_h3_image_vae_decode, minimax_h3_image_vae_encode,
    minimax_h3_image_vae_encoder_required_bytes, minimax_h3_image_vae_encoder_resident_bytes,
    minimax_h3_image_vae_load, minimax_h3_image_vae_load_encoder, minimax_h3_image_vae_open,
    minimax_h3_image_vae_required_bytes, minimax_h3_image_vae_resident_bytes,
};
use eremite_core::model::minimax_h3::quant::{
    MINIMAX_H3_RGB_CHANNELS, minimax_h3_read_tensor_bytes,
};
use eremite_core::model::minimax_h3::text_encoder::{
    MINIMAX_H3_TEXT_DEEPSTACK_LAYERS, MINIMAX_H3_TEXT_DIM, MINIMAX_H3_TEXT_PAD_TOKEN,
    minimax_h3_text_encoder_close, minimax_h3_text_encoder_encode_prompt,
    minimax_h3_text_encoder_encode_tokens, minimax_h3_text_encoder_load,
    minimax_h3_text_encoder_open, minimax_h3_text_encoder_required_bytes,
    minimax_h3_text_encoder_resident_bytes, minimax_h3_text_encoder_tensors,
    minimax_h3_text_encoder_tokenize,
};
use eremite_core::model::minimax_h3::video_vae::{
    minimax_h3_video_vae_close, minimax_h3_video_vae_decode, minimax_h3_video_vae_decode_plan,
    minimax_h3_video_vae_encode, minimax_h3_video_vae_encode_latent_t,
    minimax_h3_video_vae_encoder_required_bytes, minimax_h3_video_vae_encoder_resident_bytes,
    minimax_h3_video_vae_load, minimax_h3_video_vae_load_encoder, minimax_h3_video_vae_open,
    minimax_h3_video_vae_required_bytes, minimax_h3_video_vae_resident_bytes,
};
use eremite_core::model::minimax_h3::vision_encoder::{
    MinimaxH3RefImage, minimax_h3_encode_multimodal_prompt, minimax_h3_vae_ref_size,
    minimax_h3_vision_encoder_close, minimax_h3_vision_encoder_encode_image,
    minimax_h3_vision_encoder_load, minimax_h3_vision_encoder_open,
    minimax_h3_vision_encoder_resident_bytes, minimax_h3_vision_ref_size,
};
use eremite_core::model::model_open;
use eremite_core::platform::image::{image_decode_rgb, image_encode_png};
use eremite_core::video::{
    VIDEO_ENCODE_DEFAULT_TIMEOUT_S, VideoDecoded, video_decode_mp4_bounded, video_decoded_free,
    video_encode_mp4_with_timeout,
};

use crate::common::{
    Checker, buf_cstr_lossy, cstr_lossy, one_model, opt_env, opt_env_i32, require_env,
    require_env_any, run_on_engine_stack, to_cstring, zeroed_options,
};

/// Bytes per MiB used in status prints.
const MIB_BYTES: f64 = (1u64 << 20) as f64;
/// Bytes per GiB used in status prints.
const GIB_BYTES: f64 = (1u64 << 30) as f64;
/// Milliseconds per second used in timing prints.
const MS_PER_SEC: f64 = 1000.0;

/// Audio VAE synthetic tone test duration in seconds.
const AUDIO_TEST_SECONDS: c_int = 1;
/// Audio VAE left-channel test tone frequency in Hz.
const AUDIO_FREQ_LEFT: f64 = 440.0;
/// Audio VAE right-channel test tone frequency in Hz.
const AUDIO_FREQ_RIGHT: f64 = 880.0;
/// Audio VAE test tone amplitude.
const AUDIO_TONE_AMP: f32 = 0.4;
/// Minimum decoded stereo RMS amplitude for the audio VAE test.
const AUDIO_MIN_PCM_RMS: f64 = 0.10;
/// Minimum RMS difference between decoded stereo channels.
const AUDIO_MIN_CHANNEL_DIFF: f64 = 0.10;
/// Minimum single-tone normalized DFT magnitude ratio.
const AUDIO_MIN_TONE_CORR: f64 = 0.50;
/// Minimum encoded audio latent RMS magnitude.
const AUDIO_MIN_LATENT_RMS: f64 = 0.1;

/// Video VAE test width and height in pixels (`> 256` exercises 2x2 spatial tiling).
const VVAE_TEST_W: usize = 320;
/// Video VAE test height in pixels.
const VVAE_TEST_H: usize = 320;
/// Video VAE test frame count (22 frames map to 7 temporal latents).
const VVAE_TEST_FRAMES: usize = 22;
/// Expected temporal latent count for 22 video frames.
const VVAE_TEST_LATENT_T: c_int = 7;
/// Minimum still-frame reconstruction PSNR in dB.
const VVAE_MIN_STILL_PSNR: f64 = 24.0;
/// Minimum 22-frame video reconstruction PSNR in dB.
const VVAE_MIN_VIDEO_PSNR: f64 = 24.0;
/// Minimum margin in dB proving frame 0 and frame 21 preserve motion over cross-match.
const VVAE_MOTION_PSNR_MARGIN: f64 = 4.0;

/// Maximum token count inspected in the text encoder checkpoint test.
const MAX_TEXT_TEST_TOKENS: usize = 256;
/// Minimum cosine similarity between near-duplicate prompt hidden states.
const MIN_NEAR_DUP_COS_SIM: f64 = 0.85;

/// Expected distilled PDD step count in the MiniMax-H3-Image DiT checkpoint.
const EXPECTED_PDD_STEPS: c_int = 6;
/// Number of image VAE spatial downsampling pixels per latent cell.
const VAE_STRIDE: usize = MINIMAX_H3_VAE_SPATIAL_RATIO as usize;
/// Image VAE latent channel count as `usize`.
const VAE_CHANNELS: usize = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
/// Qwen3-VL text encoder hidden width as `usize`.
const TEXT_DIM: usize = MINIMAX_H3_TEXT_DIM as usize;
/// RGB channel count as `usize`.
const RGB_CHANNELS: usize = MINIMAX_H3_RGB_CHANNELS as usize;
/// DeepStack vision feature layer count as `usize`.
const DEEPSTACK_LAYERS: usize = MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as usize;
/// Minimum PSNR in dB for synthetic 512x512 image VAE round-trip.
const IVAE_MIN_SYNTH_PSNR: f64 = 28.0;
/// Minimum PSNR in dB for optional real reference photo VAE round-trip.
const IVAE_MIN_REF_PSNR: f64 = 26.0;
/// Maximum allowed mean pixel step across 1024x1024 VAE tile seams.
const IVAE_MAX_SEAM_DIFF: f64 = 10.0;

/// Video generation test width in pixels.
const VID_TEST_W: c_int = 512;
/// Video generation test height in pixels.
const VID_TEST_H: c_int = 288;
/// Video generation test frame count (~0.92 s at 24 fps).
const VID_TEST_FRAMES: c_int = 22;
/// Default video denoising step count.
const VID_DEFAULT_STEPS: c_int = 4;
/// Video test frame rate in fps.
const VID_FPS: c_int = 24;
/// Video test audio sample rate in Hz.
const VID_AUDIO_SR: c_int = 32_000;
/// Deterministic RNG seed for T2VA / REF2VA video generation.
const VID_SEED_T2VA: u64 = 42;
/// Deterministic RNG seed for FL2VA video generation.
const VID_SEED_FL2VA: u64 = 99;
/// Minimum RGB standard deviation for non-trivial decoded video frames.
const VID_MIN_RGB_STD: f64 = 5.0;
/// Minimum stereo PCM RMS amplitude for non-silent decoded audio.
const VID_MIN_AUDIO_RMS: f64 = 1e-4;
/// Minimum decoded stereo audio sample count for a 22-frame T2VA clip.
const VID_MIN_AUDIO_SAMPLES: c_int = 20_000;
/// Context capacity passed when opening the MiniMax-H3 video model.
const VID_MODEL_CTX: c_int = 4096;

/// Environment variables checked for the MiniMax-H3-Image DiT checkpoint.
const IMAGE_DIT_ENVS: &[&str] = &["EREMITE_MINIMAX_H3_IMAGE_DIT", "EREMITE_MINIMAX_H3_DIT"];
/// Environment variables checked for the MiniMax-H3-Image VAE checkpoint.
const IMAGE_VAE_ENVS: &[&str] = &["EREMITE_MINIMAX_H3_IMAGE_VAE", "EREMITE_MINIMAX_H3_VAE"];

/// Returns `true` when two FP32 slices match bit-for-bit (matching C `memcmp`).
fn floats_bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Computes root-mean-square energy of `values`.
fn rms_f32(values: &[f32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let sum: f64 = values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (sum / (values.len() as f64)).sqrt()
}

/// Computes normalized single-frequency DFT magnitude relative to total RMS energy.
fn tone_purity(values: &[f32], freq_hz: f64, sample_rate: i32) -> f64 {
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    let mut energy = 0.0f64;
    let sr = f64::from(sample_rate);
    for (i, &sample) in values.iter().enumerate() {
        let ang = TAU * freq_hz * (i as f64) / sr;
        let v = f64::from(sample);
        re += v * ang.cos();
        im += v * ang.sin();
        energy += v * v;
    }
    if energy <= 1e-12 {
        return 0.0;
    }
    let tone_energy = 2.0 * (re * re + im * im) / (values.len() as f64);
    (tone_energy / energy).sqrt()
}

/// Computes PSNR in dB between two equal-sized 8-bit RGB buffers.
fn rgb_psnr(a: &[u8], b: &[u8]) -> f64 {
    let sum_sq: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    let mse = sum_sq / (a.len() as f64);
    if mse <= 1e-12 {
        return 99.0;
    }
    10.0 * ((255.0 * 255.0) / mse).log10()
}

/// Computes standard deviation across raw 8-bit RGB byte samples.
fn rgb_stddev(rgb: &[u8]) -> f64 {
    let n = rgb.len() as f64;
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    for &byte in rgb {
        let v = f64::from(byte);
        sum += v;
        sq += v * v;
    }
    let mean = sum / n;
    let var = sq / n - mean * mean;
    if var > 0.0 { var.sqrt() } else { 0.0 }
}

/// Computes mean and standard deviation of `values`, returning `None` if any value is non-finite.
fn latent_stats(values: &[f32]) -> Option<(f64, f64)> {
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    for &v in values {
        if !v.is_finite() {
            return None;
        }
        let d = f64::from(v);
        sum += d;
        sq += d * d;
    }
    let n = values.len() as f64;
    let mean = sum / n;
    let var = (sq / n - mean * mean).max(0.0);
    Some((mean, var.sqrt()))
}

/// Computes overall RGB channel std and mean adjacent horizontal pixel step.
fn image_stats(rgb: &[u8], width: usize, height: usize) -> (f64, f64) {
    let std = rgb_stddev(rgb);
    let mut step = 0.0f64;
    let mut pairs = 0usize;
    let row_bytes = width * RGB_CHANNELS;
    for y in 0..height {
        let row = &rgb[y * row_bytes..(y + 1) * row_bytes];
        let pixels = row.as_chunks::<3>().0;
        for pair in pixels.windows(2) {
            step += (f64::from(pair[0][0]) - f64::from(pair[1][0])).abs();
            step += (f64::from(pair[0][1]) - f64::from(pair[1][1])).abs();
            step += (f64::from(pair[0][2]) - f64::from(pair[1][2])).abs();
            pairs += RGB_CHANNELS;
        }
    }
    (std, step / (pairs as f64))
}

/// Computes mean R, G, and B channel values across an interleaved RGB image.
fn mean_rgb(rgb: &[u8]) -> [f64; 3] {
    let pixels = rgb.as_chunks::<3>().0;
    let mut sum = [0.0f64; 3];
    for px in pixels {
        sum[0] += f64::from(px[0]);
        sum[1] += f64::from(px[1]);
        sum[2] += f64::from(px[2]);
    }
    let count = pixels.len() as f64;
    [sum[0] / count, sum[1] / count, sum[2] / count]
}

/// Computes Pearson correlation between two equal-sized 8-bit RGB buffers.
fn rgb_corr(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len() as f64;
    let ma: f64 = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mb: f64 = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xa = f64::from(x) - ma;
        let xb = f64::from(y) - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    if da <= 0.0 || db <= 0.0 {
        return 0.0;
    }
    num / (da * db).sqrt()
}

/// Rounds a clamped `[0.0, 1.0]` channel value to an 8-bit unsigned sample.
fn unit_to_u8(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Fills one synthetic animation frame containing a horizontally moving colored disk.
fn fill_video_frame(rgb: &mut [u8], frame: usize, total: usize, width: usize, height: usize) {
    let phase = if total > 1 {
        (frame as f64) / ((total - 1) as f64)
    } else {
        0.0
    };
    let cx = 0.25 + 0.50 * phase;
    let cy = 0.50 + 0.15 * (PI * phase).sin();
    let pixels = rgb.as_chunks_mut::<3>().0;
    for y in 0..height {
        let fy = (y as f64) / (height as f64);
        let row = &mut pixels[y * width..(y + 1) * width];
        for (x, px) in row.iter_mut().enumerate() {
            let fx = (x as f64) / (width as f64);
            let dx = fx - cx;
            let dy = fy - cy;
            let spot = (-28.0 * (dx * dx + dy * dy)).exp();
            let r = 0.15 + 0.35 * fx + 0.50 * spot;
            let g = 0.20 + 0.45 * fy + 0.25 * (1.0 - spot) * (PI * fx).sin();
            let b = 0.70 - 0.45 * fy + 0.20 * spot * (1.0 - phase);
            *px = [unit_to_u8(r), unit_to_u8(g), unit_to_u8(b)];
        }
    }
}

/// Fills a smooth colorful RGB test image for the image VAE round-trip check.
fn fill_image_vae_pattern(rgb: &mut [u8], width: usize, height: usize) {
    let pixels = rgb.as_chunks_mut::<3>().0;
    for y in 0..height {
        let fy = (y as f64) / (height as f64);
        let row = &mut pixels[y * width..(y + 1) * width];
        for (x, px) in row.iter_mut().enumerate() {
            let fx = (x as f64) / (width as f64);
            let dx = fx - 0.5;
            let dy = fy - 0.5;
            let ring = (-18.0 * (dx * dx + dy * dy)).exp();
            let r = 0.2 + 0.6 * fx + 0.2 * ring;
            let g = 0.15 + 0.55 * fy + 0.25 * (PI * fx).sin() * (PI * fy).sin();
            let b = 0.75 - 0.5 * fx * fy + 0.2 * ring;
            *px = [unit_to_u8(r), unit_to_u8(g), unit_to_u8(b)];
        }
    }
}

/// Fills a deterministic smooth latent `[VAE_CHANNELS, h_lat, w_lat]`.
fn fill_smooth_latent(z: &mut [f32], h_lat: usize, w_lat: usize) {
    let plane = h_lat * w_lat;
    for c in 0..VAE_CHANNELS {
        let cf = c as f32;
        for y in 0..h_lat {
            let fy = (y as f32) / (h_lat as f32);
            let row_off = c * plane + y * w_lat;
            for x in 0..w_lat {
                let fx = (x as f32) / (w_lat as f32);
                z[row_off + x] =
                    0.3 * (PI_F32 * (fx + 0.1 * cf)).sin() * (PI_F32 * (fy + 0.07 * cf)).cos();
            }
        }
    }
}

/// Summarizes and validates finiteness and non-zero mean absolute value for hidden states.
fn check_hidden_states(data: &[f32], seq_len: c_int) -> bool {
    let mut sum_abs = 0.0f64;
    let mut min_v = data[0];
    let mut max_v = data[0];
    for &v in data {
        if !v.is_finite() {
            return false;
        }
        sum_abs += f64::from(v.abs());
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let mean_abs = sum_abs / (data.len() as f64);
    println!(
        "hidden [{seq_len}, {TEXT_DIM}]: min={min_v:.4} max={max_v:.4} mean_abs={mean_abs:.4} first4=({:.4}, {:.4}, {:.4}, {:.4})",
        data[0], data[1], data[2], data[3]
    );
    mean_abs > 0.0
}

/// Returns a zero-initialized [`VideoRequest`].
fn empty_video_request(prompt: *const c_char, steps: c_int, seed: u64) -> VideoRequest {
    VideoRequest {
        prompt,
        width: VID_TEST_W,
        height: VID_TEST_H,
        seconds: 0,
        frames: VID_TEST_FRAMES,
        steps,
        shift_video: 0.0,
        shift_audio: 0.0,
        seed,
        first_frame: VideoMediaInput {
            data: ptr::null(),
            len: 0,
        },
        last_frame: VideoMediaInput {
            data: ptr::null(),
            len: 0,
        },
        ref_images: ptr::null(),
        ref_image_count: 0,
        ref_videos: ptr::null(),
        ref_video_audios: ptr::null(),
        ref_video_count: 0,
        ref_audios: ptr::null(),
        ref_audio_count: 0,
        ref_image_max: 0,
        encode_timeout_s: 0.0,
    }
}

/// Returns a zero-initialized [`VideoResult`].
fn empty_video_result() -> VideoResult {
    // SAFETY: All-zero representation initializes pointers to null, counts to zero, and NUL error buffer.
    unsafe { core::mem::zeroed() }
}

/// Synthesizes a colorful PNG first frame for FL2VA and REF2VA tests.
fn make_test_first_frame_png(width: usize, height: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; width * height * RGB_CHANNELS];
    let pixels = rgb.as_chunks_mut::<3>().0;
    for y in 0..height {
        let row = &mut pixels[y * width..(y + 1) * width];
        for (x, px) in row.iter_mut().enumerate() {
            *px = [
                (40 + (x * 180) / width) as u8,
                (60 + (y * 160) / height) as u8,
                (180 - (y * 120) / height) as u8,
            ];
        }
    }
    let mut out_len: usize = 0;
    let mut err: *const c_char = ptr::null();
    // SAFETY: `rgb` holds `width * height * 3` bytes across the synchronous PNG encode call.
    unsafe {
        let png = image_encode_png(
            rgb.as_ptr(),
            width as c_int,
            height as c_int,
            &raw mut out_len,
            &raw mut err,
        );
        assert!(
            !png.is_null(),
            "image_encode_png failed: {}",
            cstr_lossy(err)
        );
        let vec = core::slice::from_raw_parts(png, out_len).to_vec();
        libc::free(png.cast::<c_void>());
        vec
    }
}

/// Synthesizes a short 5-frame MP4 clip with stereo audio for REF2VA testing.
fn make_test_ref_video_mp4(width: usize, height: usize) -> Vec<u8> {
    let frames = 5usize;
    let mut rgb = vec![0u8; frames * width * height * RGB_CHANNELS];
    let pixels = rgb.as_chunks_mut::<3>().0;
    for f in 0..frames {
        for y in 0..height {
            let start = (f * height + y) * width;
            let row = &mut pixels[start..start + width];
            for (x, px) in row.iter_mut().enumerate() {
                *px = [
                    ((x * 200) / width + f * 8) as u8,
                    ((y * 200) / height) as u8,
                    (120 + f * 20) as u8,
                ];
            }
        }
    }
    let samples = 6667usize;
    let mut pcm = vec![0.0f32; 2 * samples];
    for i in 0..samples {
        let t = (i as f64) / f64::from(VID_AUDIO_SR);
        pcm[i] = 0.2 * (TAU * 440.0 * t).sin() as f32;
        pcm[samples + i] = 0.2 * (TAU * 660.0 * t).sin() as f32;
    }
    let mut out_len: usize = 0;
    let mut err: *const c_char = ptr::null();
    // SAFETY: `rgb` and `pcm` match the declared geometry across `video_encode_mp4_with_timeout`.
    unsafe {
        let mp4 = video_encode_mp4_with_timeout(
            rgb.as_ptr(),
            frames as c_int,
            width as c_int,
            height as c_int,
            VID_FPS,
            pcm.as_ptr(),
            samples as c_int,
            VID_AUDIO_SR,
            VIDEO_ENCODE_DEFAULT_TIMEOUT_S,
            ptr::null(),
            &raw mut out_len,
            &raw mut err,
        );
        assert!(
            !mp4.is_null(),
            "video_encode_mp4_with_timeout failed: {}",
            cstr_lossy(err)
        );
        let vec = core::slice::from_raw_parts(mp4, out_len).to_vec();
        libc::free(mp4.cast::<c_void>());
        vec
    }
}

/// Opens a fresh Metal GPU handle using the embedded kernel library source.
///
/// # Safety
/// Must be called on a thread allowed to initialize Metal devices.
unsafe fn compile_embedded_gpu() -> *mut eremite_core::gpu::Gpu {
    // SAFETY: `kernel_library_source` returns a static UTF-8 source buffer and length.
    unsafe {
        let mut source_bytes: usize = 0;
        let source = kernel_library_source(&raw mut source_bytes);
        gpu_new(source, source_bytes)
    }
}

/// Compares solo and sliced denoising on the same checkpoint and synthetic prompt.
fn check_dit_schedules(weights: String, video: bool) {
    use eremite_core::gpu::gpu_return_freed_memory;
    use eremite_core::memory::memory_free;
    use eremite_core::model::minimax_h3::dit::{
        MinimaxH3VideoSampleParams, minimax_h3_dit_has_audio, minimax_h3_dit_sample_video,
        minimax_h3_video_audio_t, minimax_h3_video_latent_t,
    };
    use eremite_core::model::minimax_h3::quant::{MinimaxH3RunHooks, minimax_h3_fill_gaussian};

    let _guard = one_model();
    run_on_engine_stack(move || {
        let path = to_cstring(&weights);
        // A 16 by 16 latent gives 64 patches. Seven prompt rows force a partial final slice.
        let side = 16;
        let tokens = 7;
        let seed = 42;
        // The shortest video exercises both the visual and stereo outputs.
        let frames = 5;
        let t_lat = if video {
            minimax_h3_video_latent_t(frames)
        } else {
            1
        };
        let audio_t = if video {
            minimax_h3_video_audio_t(frames)
        } else {
            0
        };
        let visual_len = VAE_CHANNELS * (t_lat * side * side) as usize;
        let audio_len = (MINIMAX_H3_AUDIO_LATENT_CHANNELS
            * MINIMAX_H3_AUDIO_STEREO_CHANNELS
            * audio_t) as usize;
        let peers = 1;
        // No measured turn budget forces single-tile slices throughout the request.
        let shared = MinimaxH3RunHooks {
            other_passes: &raw const peers,
            ..Default::default()
        };

        // SAFETY: The model, prompt and hooks stay live for both synchronous calls.
        // Visual and audio latents have disjoint ranges of the same allocation.
        unsafe {
            let memory = memory_new();
            let mut account = MemoryAccount::default();
            memory_account_init(memory, &raw mut account, c"minimax-h3-schedule".as_ptr(), 0);
            let gpu = compile_embedded_gpu();
            let dit = minimax_h3_dit_open(gpu, &raw mut account, path.as_ptr());
            assert!(!dit.is_null());
            assert_eq!(minimax_h3_dit_has_audio(dit) != 0, video);
            let hidden = TEXT_DIM * tokens as usize;
            let mut prompt = gpu_alloc(gpu, memory_shared(memory), hidden * size_of::<f32>());
            minimax_h3_fill_gaussian(prompt.ptr.cast(), hidden, seed);
            let sample = |hooks| {
                let mut result = vec![f32::NAN; visual_len + audio_len];
                let ok = if video {
                    let params = MinimaxH3VideoSampleParams {
                        text_hidden: &raw const prompt,
                        text_len: tokens,
                        text_tags: ptr::null(),
                        keyframes: ptr::null(),
                        keyframe_count: 0,
                        refs: ptr::null(),
                        ref_count: 0,
                        t_lat,
                        h_lat: side,
                        w_lat: side,
                        audio_t,
                        steps: 1,
                        shift_video: 0.0,
                        shift_audio: 0.0,
                        seed,
                        lora: ptr::null(),
                        out_video_latents: result.as_mut_ptr(),
                        out_audio_latents: result.as_mut_ptr().add(visual_len),
                        hooks,
                    };
                    minimax_h3_dit_sample_video(dit, &raw const params)
                } else {
                    minimax_h3_dit_sample(
                        dit,
                        &raw const prompt,
                        tokens,
                        ptr::null(),
                        ptr::null(),
                        0,
                        side,
                        side,
                        seed,
                        result.as_mut_ptr(),
                        hooks,
                    )
                };
                assert_ne!(ok, 0);
                assert!(result.iter().all(|v| v.is_finite()));
                result
            };
            let solo = sample(ptr::null());
            let sliced = sample(&raw const shared);
            gpu_free(&raw mut prompt);
            minimax_h3_dit_close(dit);
            gpu_return_freed_memory(gpu);
            memory_free(memory);

            assert!(
                floats_bit_equal(&solo[..visual_len], &sliced[..visual_len]),
                "sharing the GPU changed visual latents"
            );
            if video {
                assert!(
                    floats_bit_equal(&solo[visual_len..], &sliced[visual_len..]),
                    "sharing the GPU changed audio latents"
                );
            }
        }
    });
}

/// Checks that image denoising keeps the same bits when the GPU is shared.
#[test]
#[ignore = "requires local checkpoint"]
fn model_minimax_h3_image_schedule() {
    if let Some(path) = require_env_any(IMAGE_DIT_ENVS) {
        check_dit_schedules(path, false);
    }
}

/// Checks that video and audio denoising keep the same bits without a low-rank adapter.
#[test]
#[ignore = "requires local checkpoint"]
fn model_minimax_h3_video_schedule() {
    if let Some(path) = require_env("EREMITE_MINIMAX_H3_VIDEO_DIT") {
        check_dit_schedules(path, true);
    }
}

/// Tests MiniMax-H3 Audio VAE (BigVGAN decoder + DAC encoder) stereo tone round-trip.
///
/// Ports `tests/model/minimax_h3_audio_vae.c`.
///
/// Required env var: `EREMITE_MINIMAX_H3_AUDIO_VAE`.
#[test]
#[ignore = "requires local checkpoint"]
fn model_minimax_h3_audio_vae() {
    let Some(weights) = require_env("EREMITE_MINIMAX_H3_AUDIO_VAE") else {
        return;
    };
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_weights = to_cstring(&weights);
        let test_samples = (AUDIO_TEST_SECONDS * MINIMAX_H3_AUDIO_SAMPLE_RATE) as usize;
        let test_latent_t = AUDIO_TEST_SECONDS * MINIMAX_H3_AUDIO_LATENT_RATE;
        let stereo_ch = MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize;

        // SAFETY: Drives Audio VAE C-ABI functions with owned Rust buffers of exact required sizes.
        unsafe {
            let memory = memory_new();
            let mut account = MemoryAccount::default();
            memory_account_init(
                memory,
                &raw mut account,
                c"minimax-h3-audio-vae-test".as_ptr(),
                0,
            );
            let gpu = compile_embedded_gpu();
            let vae = minimax_h3_audio_vae_open(gpu, &raw mut account, c_weights.as_ptr());
            checks.check(!vae.is_null(), "audio VAE opened");
            if vae.is_null() {
                checks.finish();
                return;
            }
            println!(
                "required decoder: {:.2} MiB, encoder: {:.2} MiB",
                (minimax_h3_audio_vae_required_bytes(vae) as f64) / MIB_BYTES,
                (minimax_h3_audio_vae_encoder_required_bytes(vae) as f64) / MIB_BYTES
            );

            let t0 = monotonic_seconds();
            checks.check(
                minimax_h3_audio_vae_load(vae) == 1,
                "decoder weights loaded",
            );
            checks.check(
                minimax_h3_audio_vae_load_encoder(vae) == 1,
                "encoder weights loaded",
            );
            println!(
                "loaded both groups in {:.1} ms (dec {:.2} MiB, enc {:.2} MiB)",
                (monotonic_seconds() - t0) * MS_PER_SEC,
                (minimax_h3_audio_vae_resident_bytes(vae) as f64) / MIB_BYTES,
                (minimax_h3_audio_vae_encoder_resident_bytes(vae) as f64) / MIB_BYTES
            );

            let mut pcm_in = vec![0.0f32; stereo_ch * test_samples];
            let sr = f64::from(MINIMAX_H3_AUDIO_SAMPLE_RATE);
            for i in 0..test_samples {
                let t = (i as f64) / sr;
                pcm_in[i] = AUDIO_TONE_AMP * (TAU * AUDIO_FREQ_LEFT * t).sin() as f32;
                pcm_in[test_samples + i] =
                    AUDIO_TONE_AMP * (TAU * AUDIO_FREQ_RIGHT * t).sin() as f32;
            }

            let lat_t = minimax_h3_audio_vae_encoded_frames(test_samples as c_int);
            checks.check(
                lat_t == test_latent_t,
                "encoded frame count matches 40 Hz rate",
            );
            let lat_elems =
                (MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize) * stereo_ch * (lat_t.max(0) as usize);
            let mut latents = vec![0.0f32; lat_elems];

            let t_enc = monotonic_seconds();
            let enc_ok = minimax_h3_audio_vae_encode(
                vae,
                pcm_in.as_ptr(),
                test_samples as c_int,
                latents.as_mut_ptr(),
                ptr::null(),
            );
            let enc_ms = (monotonic_seconds() - t_enc) * MS_PER_SEC;
            checks.check(enc_ok == 1, "stereo audio encoded");
            let lat_finite = latents.iter().all(|v| v.is_finite());
            let lat_rms = rms_f32(&latents);
            if latents.len() >= 4 {
                println!(
                    "encode {enc_ms:.1} ms: latent rms={lat_rms:.4} z[0..3]={:.5},{:.5},{:.5},{:.5}",
                    latents[0], latents[1], latents[2], latents[3]
                );
            }
            checks.check(
                lat_finite && lat_rms > AUDIO_MIN_LATENT_RMS,
                "encoded latents finite and non-trivial",
            );

            let mut pcm_out = vec![0.0f32; stereo_ch * test_samples];
            let t_dec = monotonic_seconds();
            let dec_ok = minimax_h3_audio_vae_decode(
                vae,
                latents.as_ptr(),
                lat_t,
                pcm_out.as_mut_ptr(),
                ptr::null(),
            );
            let dec_ms = (monotonic_seconds() - t_dec) * MS_PER_SEC;
            checks.check(dec_ok == 1, "stereo audio decoded");

            let pcm_ok = pcm_out
                .iter()
                .all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v));
            checks.check(pcm_ok, "decoded PCM finite and clamped to [-1, 1]");

            let left = &pcm_out[..test_samples];
            let right = &pcm_out[test_samples..2 * test_samples];
            let rms_l = rms_f32(left);
            let rms_r = rms_f32(right);
            let pur_l_440 = tone_purity(left, AUDIO_FREQ_LEFT, MINIMAX_H3_AUDIO_SAMPLE_RATE);
            let pur_l_880 = tone_purity(left, AUDIO_FREQ_RIGHT, MINIMAX_H3_AUDIO_SAMPLE_RATE);
            let pur_r_880 = tone_purity(right, AUDIO_FREQ_RIGHT, MINIMAX_H3_AUDIO_SAMPLE_RATE);
            let pur_r_440 = tone_purity(right, AUDIO_FREQ_LEFT, MINIMAX_H3_AUDIO_SAMPLE_RATE);
            let diff_sum: f64 = left
                .iter()
                .zip(right)
                .map(|(&l, &r)| {
                    let d = f64::from(l) - f64::from(r);
                    d * d
                })
                .sum();
            let diff_rms = (diff_sum / (test_samples as f64)).sqrt();
            println!(
                "decode {dec_ms:.1} ms: rms_l={rms_l:.4} rms_r={rms_r:.4} diff_rms={diff_rms:.4} L(440={pur_l_440:.3},880={pur_l_880:.3}) R(880={pur_r_880:.3},440={pur_r_440:.3}) pcm[0..3]={:.5},{:.5},{:.5},{:.5}",
                pcm_out[0], pcm_out[1], pcm_out[2], pcm_out[3]
            );
            checks.check(
                rms_l > AUDIO_MIN_PCM_RMS && rms_r > AUDIO_MIN_PCM_RMS,
                "decoded stereo channels carry signal",
            );
            checks.check(
                diff_rms > AUDIO_MIN_CHANNEL_DIFF,
                "decoded stereo channels stay distinct",
            );
            checks.check(
                pur_l_440 > AUDIO_MIN_TONE_CORR
                    && pur_l_440 > pur_l_880
                    && pur_r_880 > AUDIO_MIN_TONE_CORR
                    && pur_r_880 > pur_r_440,
                "decoded tones preserve 440 Hz left and 880 Hz right frequencies",
            );

            minimax_h3_audio_vae_close(vae);
        }
        checks.finish();
    });
}

/// Tests MiniMax-H3 Video VAE (3D ViT decoder + causal 3D CNN encoder) still and 22-frame round-trips.
///
/// Ports `tests/model/minimax_h3_video_vae.c`.
///
/// Required env var: `EREMITE_MINIMAX_H3_VIDEO_VAE`.
#[test]
#[ignore = "requires local checkpoint"]
fn model_minimax_h3_video_vae() {
    use eremite_core::engine::pass::{
        PASS_WAIT_OTHER, PassWait, pass_block, pass_free, pass_new, pass_resume, pass_waiting_for,
    };
    use eremite_core::gpu::{gpu_count_uncommitted_in_queue, gpu_has_finished, gpu_last_committed};
    use eremite_core::model::minimax_h3::{quant::MinimaxH3RunHooks, video_vae::MinimaxH3VideoVae};
    use std::sync::atomic::{AtomicI32, Ordering};

    /// A still-frame decode interrupted at a known cooperative yield.
    struct Decode {
        /// Loaded decoder shared with the ordinary round trip.
        vae: *mut MinimaxH3VideoVae,
        /// One frame of encoded input.
        latent: *const f32,
        /// Caller-owned RGB storage.
        output: *mut u8,
        /// Cancellation and scheduling state for this pass.
        hooks: MinimaxH3RunHooks,
        /// Decoder result after resuming the pass.
        result: c_int,
    }

    /// Run on a private pass stack so the test can cancel between decoder layers.
    unsafe extern "C" fn decode_still(arg: *mut c_void) {
        let job = arg.cast::<Decode>();
        // SAFETY: The test keeps the decoder, buffers and hooks alive through pass_free.
        unsafe {
            (*job).result = minimax_h3_video_vae_decode(
                (*job).vae,
                (*job).latent,
                1,
                (VVAE_TEST_H / VAE_STRIDE) as c_int,
                (VVAE_TEST_W / VAE_STRIDE) as c_int,
                (*job).output,
                &raw const (*job).hooks,
            );
        }
    }
    let Some(weights) = require_env("EREMITE_MINIMAX_H3_VIDEO_VAE") else {
        return;
    };
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_weights = to_cstring(&weights);

        // SAFETY: Drives Video VAE C-ABI functions with owned Rust buffers sized to 320x320.
        unsafe {
            let memory = memory_new();
            let mut account = MemoryAccount::default();
            memory_account_init(
                memory,
                &raw mut account,
                c"minimax-h3-video-vae-test".as_ptr(),
                0,
            );
            let gpu = compile_embedded_gpu();
            let vae = minimax_h3_video_vae_open(gpu, &raw mut account, c_weights.as_ptr());
            checks.check(!vae.is_null(), "video VAE opened");
            if vae.is_null() {
                checks.finish();
                return;
            }
            println!(
                "required decoder: {:.2} MiB, encoder: {:.2} MiB",
                (minimax_h3_video_vae_required_bytes(vae) as f64) / MIB_BYTES,
                (minimax_h3_video_vae_encoder_required_bytes(vae) as f64) / MIB_BYTES
            );

            let t0 = monotonic_seconds();
            checks.check(
                minimax_h3_video_vae_load(vae) == 1,
                "decoder weights loaded",
            );
            checks.check(
                minimax_h3_video_vae_load_encoder(vae) == 1,
                "encoder weights loaded",
            );
            println!(
                "loaded both groups in {:.1} ms (dec {:.2} MiB, enc {:.2} MiB)",
                (monotonic_seconds() - t0) * MS_PER_SEC,
                (minimax_h3_video_vae_resident_bytes(vae) as f64) / MIB_BYTES,
                (minimax_h3_video_vae_encoder_resident_bytes(vae) as f64) / MIB_BYTES
            );

            let h_lat = VVAE_TEST_H / VAE_STRIDE;
            let w_lat = VVAE_TEST_W / VAE_STRIDE;
            let frame_bytes = VVAE_TEST_H * VVAE_TEST_W * RGB_CHANNELS;

            // 1. Still-frame (T=1) 320x320 tiled round-trip.
            let mut still_in = vec![0u8; frame_bytes];
            let mut still_out = vec![0u8; frame_bytes];
            let mut still_z = vec![0.0f32; VAE_CHANNELS * h_lat * w_lat];
            fill_video_frame(&mut still_in, 0, 1, VVAE_TEST_W, VVAE_TEST_H);

            let t_se = monotonic_seconds();
            checks.check(
                minimax_h3_video_vae_encode(
                    vae,
                    still_in.as_ptr(),
                    1,
                    VVAE_TEST_W as c_int,
                    VVAE_TEST_H as c_int,
                    still_z.as_mut_ptr(),
                    ptr::null(),
                ) == 1,
                "still frame encoded",
            );
            let still_enc_ms = (monotonic_seconds() - t_se) * MS_PER_SEC;
            let t_sd = monotonic_seconds();
            checks.check(
                minimax_h3_video_vae_decode(
                    vae,
                    still_z.as_ptr(),
                    1,
                    h_lat as c_int,
                    w_lat as c_int,
                    still_out.as_mut_ptr(),
                    ptr::null(),
                ) == 1,
                "still frame decoded",
            );
            let still_dec_ms = (monotonic_seconds() - t_sd) * MS_PER_SEC;
            // The embedding yields first. Cancel at the first block boundary,
            // where the next block can already be using the workspace.
            let cancel = AtomicI32::new(0);
            let wait = PassWait::default();
            let mut replay = vec![0; frame_bytes];
            let mut job = Decode {
                vae,
                latent: still_z.as_ptr(),
                output: replay.as_mut_ptr(),
                hooks: MinimaxH3RunHooks {
                    yield_wait: &raw const wait,
                    cancelled: &raw const cancel,
                    ..Default::default()
                },
                result: -1,
            };
            let pass = pass_new(
                decode_still,
                (&raw mut job).cast(),
                crate::common::ENGINE_STACK_BYTES,
            );
            let mut yields = 0;
            while pass_resume(pass) == 0 {
                if pass_waiting_for(pass) == PASS_WAIT_OTHER {
                    yields += 1;
                    if yields == 2 {
                        cancel.store(1, Ordering::Release);
                    }
                }
                pass_block(pass);
            }
            pass_free(pass);
            checks.check(
                yields == 2
                    && job.result == 0
                    && gpu_count_uncommitted_in_queue(gpu) == 0
                    && gpu_has_finished(gpu, gpu_last_committed(gpu)) != 0,
                "cancelled decoder drains all pending work before freeing its buffers",
            );
            let peer = 1;
            let shared_hooks = MinimaxH3RunHooks {
                other_passes: &raw const peer,
                ..Default::default()
            };
            checks.check(
                minimax_h3_video_vae_decode(
                    vae,
                    still_z.as_ptr(),
                    1,
                    h_lat as c_int,
                    w_lat as c_int,
                    replay.as_mut_ptr(),
                    &raw const shared_hooks,
                ) == 1
                    && replay == still_out,
                "contended decode after cancellation matches the pipelined output byte for byte",
            );
            let still_psnr = rgb_psnr(&still_in, &still_out);
            println!(
                "still 320x320: enc {still_enc_ms:.1} ms, dec {still_dec_ms:.1} ms, PSNR {still_psnr:.2} dB"
            );
            checks.check(
                still_psnr >= VVAE_MIN_STILL_PSNR,
                "still frame PSNR >= 24 dB",
            );

            // 2. 22-frame (t_lat=7) 320x320 moving video round-trip.
            checks.check(
                minimax_h3_video_vae_encode_latent_t(VVAE_TEST_FRAMES as c_int)
                    == VVAE_TEST_LATENT_T,
                "22 frames map to 7 latents",
            );
            checks.check(
                minimax_h3_video_vae_decode_plan(VVAE_TEST_LATENT_T).out_frames
                    == VVAE_TEST_FRAMES as c_int,
                "7 latents decode back to 22 frames",
            );
            let mut vid_in = vec![0u8; VVAE_TEST_FRAMES * frame_bytes];
            let mut vid_out = vec![0u8; VVAE_TEST_FRAMES * frame_bytes];
            let mut vid_z =
                vec![0.0f32; VAE_CHANNELS * (VVAE_TEST_LATENT_T as usize) * h_lat * w_lat];
            for f in 0..VVAE_TEST_FRAMES {
                let dst = &mut vid_in[f * frame_bytes..(f + 1) * frame_bytes];
                fill_video_frame(dst, f, VVAE_TEST_FRAMES, VVAE_TEST_W, VVAE_TEST_H);
            }

            let t_ve = monotonic_seconds();
            checks.check(
                minimax_h3_video_vae_encode(
                    vae,
                    vid_in.as_ptr(),
                    VVAE_TEST_FRAMES as c_int,
                    VVAE_TEST_W as c_int,
                    VVAE_TEST_H as c_int,
                    vid_z.as_mut_ptr(),
                    ptr::null(),
                ) == 1,
                "22-frame video encoded",
            );
            let vid_enc_ms = (monotonic_seconds() - t_ve) * MS_PER_SEC;
            let t_vd = monotonic_seconds();
            checks.check(
                minimax_h3_video_vae_decode(
                    vae,
                    vid_z.as_ptr(),
                    VVAE_TEST_LATENT_T,
                    h_lat as c_int,
                    w_lat as c_int,
                    vid_out.as_mut_ptr(),
                    ptr::null(),
                ) == 1,
                "22-frame video decoded",
            );
            let vid_dec_ms = (monotonic_seconds() - t_vd) * MS_PER_SEC;

            let last_off = (VVAE_TEST_FRAMES - 1) * frame_bytes;
            let vid_psnr = rgb_psnr(&vid_in, &vid_out);
            let f0_match = rgb_psnr(&vid_in[..frame_bytes], &vid_out[..frame_bytes]);
            let f_last_match = rgb_psnr(
                &vid_in[last_off..last_off + frame_bytes],
                &vid_out[last_off..last_off + frame_bytes],
            );
            let f_cross = rgb_psnr(
                &vid_in[..frame_bytes],
                &vid_out[last_off..last_off + frame_bytes],
            );
            println!(
                "video 22x320x320: enc {vid_enc_ms:.1} ms, dec {vid_dec_ms:.1} ms, PSNR {vid_psnr:.2} dB (f0={f0_match:.2}, f21={f_last_match:.2}, cross={f_cross:.2})"
            );
            checks.check(
                vid_psnr >= VVAE_MIN_VIDEO_PSNR,
                "22-frame video PSNR >= 24 dB",
            );
            checks.check(
                f0_match > f_cross + VVAE_MOTION_PSNR_MARGIN
                    && f_last_match > f_cross + VVAE_MOTION_PSNR_MARGIN,
                "temporal motion preserved between first and last frame",
            );

            minimax_h3_video_vae_close(vae);
        }
        checks.finish();
    });
}

/// Tests MiniMax-H3's Qwen3-VL-32B NVFP4 text encoder determinism, embedding parity, and similarity.
///
/// Ports `tests/model/minimax_h3_text_encoder.c`.
///
/// Required env vars:
/// - `EREMITE_MINIMAX_H3_TEXT_ENCODER`
/// - `EREMITE_MINIMAX_H3_TOKENIZER`
#[test]
#[ignore = "requires local checkpoint"]
fn model_minimax_h3_text_encoder() {
    let Some(weights) = require_env("EREMITE_MINIMAX_H3_TEXT_ENCODER") else {
        return;
    };
    let Some(tokenizer) = require_env("EREMITE_MINIMAX_H3_TOKENIZER") else {
        return;
    };
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_weights = to_cstring(&weights);
        let c_tokenizer = to_cstring(&tokenizer);

        // SAFETY: Runs text encoder C-ABI calls and releases all GPU buffers before closing.
        unsafe {
            let memory = memory_new();
            let mut account = MemoryAccount::default();
            memory_account_init(
                memory,
                &raw mut account,
                c"minimax-h3-text-test".as_ptr(),
                0,
            );
            let slot = memory_shared(memory);
            let gpu = compile_embedded_gpu();

            let enc = minimax_h3_text_encoder_open(
                gpu,
                &raw mut account,
                c_weights.as_ptr(),
                c_tokenizer.as_ptr(),
            );
            let required = minimax_h3_text_encoder_required_bytes(enc);
            println!("required weights: {:.2} GiB", (required as f64) / GIB_BYTES);

            let t0 = monotonic_seconds();
            let loaded = minimax_h3_text_encoder_load(enc);
            let load_s = monotonic_seconds() - t0;
            println!(
                "loaded in {load_s:.2} s (resident {:.2} GiB)",
                (minimax_h3_text_encoder_resident_bytes(enc) as f64) / GIB_BYTES
            );
            checks.check(loaded != 0, "Qwen3-VL-32B NVFP4 text encoder loads cleanly");

            let mut empty_ids = [0 as c_int; MAX_TEXT_TEST_TOKENS];
            let empty_n = minimax_h3_text_encoder_tokenize(
                enc,
                c"".as_ptr(),
                empty_ids.as_mut_ptr(),
                MAX_TEXT_TEST_TOKENS as c_int,
            );
            checks.check(
                empty_n == 1 && empty_ids[0] == MINIMAX_H3_TEXT_PAD_TOKEN,
                "empty prompt tokenizes to a single pad token",
            );

            let prompt = c"A red apple on a wooden table in soft morning light.";
            let mut ids = [0 as c_int; MAX_TEXT_TEST_TOKENS];
            let tok_n = minimax_h3_text_encoder_tokenize(
                enc,
                prompt.as_ptr(),
                ids.as_mut_ptr(),
                MAX_TEXT_TEST_TOKENS as c_int,
            );
            print!("prompt tokens ({tok_n}):");
            for &id in &ids[..tok_n.max(0) as usize] {
                print!(" {id}");
            }
            println!();
            checks.check(
                tok_n > 0 && tok_n < MAX_TEXT_TEST_TOKENS as c_int,
                "prompt tokenizes cleanly",
            );

            let mut hidden = Buf::default();
            let mut seq_len: c_int = 0;
            let t1 = monotonic_seconds();
            let encoded = minimax_h3_text_encoder_encode_prompt(
                enc,
                prompt.as_ptr(),
                slot,
                &raw mut hidden,
                &raw mut seq_len,
                ptr::null(),
            );
            println!(
                "encoded {seq_len} tokens in {:.1} ms",
                (monotonic_seconds() - t1) * MS_PER_SEC
            );
            let hidden_ok = encoded != 0
                && seq_len == tok_n
                && !hidden.ptr.is_null()
                && check_hidden_states(
                    core::slice::from_raw_parts(
                        hidden.ptr.cast::<f32>(),
                        (seq_len as usize) * TEXT_DIM,
                    ),
                    seq_len,
                );
            checks.check(
                hidden_ok,
                "text encoder produces finite nonzero layer-49 hidden states",
            );

            // Determinism check.
            let mut hidden2 = Buf::default();
            let mut seq_len2: c_int = 0;
            let t2 = monotonic_seconds();
            let encoded2 = minimax_h3_text_encoder_encode_prompt(
                enc,
                prompt.as_ptr(),
                slot,
                &raw mut hidden2,
                &raw mut seq_len2,
                ptr::null(),
            );
            println!(
                "second encode of {seq_len2} tokens in {:.1} ms",
                (monotonic_seconds() - t2) * MS_PER_SEC
            );
            let det_ok = if encoded != 0
                && encoded2 != 0
                && seq_len == seq_len2
                && !hidden.ptr.is_null()
                && !hidden2.ptr.is_null()
            {
                let total = (seq_len as usize) * TEXT_DIM;
                let a = core::slice::from_raw_parts(hidden.ptr.cast::<f32>(), total);
                let b = core::slice::from_raw_parts(hidden2.ptr.cast::<f32>(), total);
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
                    <= 0.0
            } else {
                false
            };
            checks.check(det_ok, "repeated encoding is bit-exact deterministic");

            // Regression check 1: GPU aligned embedding lookup matches CPU row bit for bit.
            let single_id = ids[0];
            let neg_id: c_int = -1;
            let mut h_gpu_emb = gpu_alloc(gpu, slot, TEXT_DIM * size_of::<f32>());
            let mut h_cpu_emb = gpu_alloc(gpu, slot, TEXT_DIM * size_of::<f32>());
            let mut emb_override = gpu_alloc(gpu, slot, TEXT_DIM * size_of::<f32>());
            let ti = minimax_h3_text_encoder_tensors(enc);
            let ew = tensor_index_get(ti, c"model.embed_tokens.weight".as_ptr());
            let es = tensor_index_get(ti, c"model.embed_tokens.weight_scale".as_ptr());
            let mut row_t = ew;
            row_t.off += (single_id as u64) * (TEXT_DIM as u64);
            row_t.size = TEXT_DIM as u64;
            let mut row_i8 = vec![0i8; TEXT_DIM];
            minimax_h3_read_tensor_bytes(row_t, row_i8.as_mut_ptr().cast::<c_void>(), TEXT_DIM);
            let mut scale_t = es;
            scale_t.off += (single_id as u64) * (size_of::<f32>() as u64);
            scale_t.size = size_of::<f32>() as u64;
            let mut row_scale = 0.0f32;
            minimax_h3_read_tensor_bytes(
                scale_t,
                (&raw mut row_scale).cast::<c_void>(),
                size_of::<f32>(),
            );
            let ov = core::slice::from_raw_parts_mut(emb_override.ptr.cast::<f32>(), TEXT_DIM);
            for (dst, &q) in ov.iter_mut().zip(&row_i8) {
                *dst = f32::from(q) * row_scale;
            }

            let ok_g = minimax_h3_text_encoder_encode_tokens(
                enc,
                &raw const single_id,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                1,
                &raw mut h_gpu_emb,
                ptr::null(),
            );
            let ok_c = minimax_h3_text_encoder_encode_tokens(
                enc,
                &raw const neg_id,
                ptr::null(),
                &raw const emb_override,
                ptr::null(),
                ptr::null(),
                0,
                1,
                &raw mut h_cpu_emb,
                ptr::null(),
            );
            let gpu_row = core::slice::from_raw_parts(h_gpu_emb.ptr.cast::<f32>(), TEXT_DIM);
            let cpu_row = core::slice::from_raw_parts(h_cpu_emb.ptr.cast::<f32>(), TEXT_DIM);
            let emb_diff = gpu_row
                .iter()
                .zip(cpu_row)
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            println!("embed lookup vs CPU row max_diff: {emb_diff:.6}");
            checks.check(
                ok_g != 0 && ok_c != 0 && emb_diff <= 0.0,
                "GPU aligned embedding lookup matches CPU row bit for bit",
            );
            gpu_free(&raw mut emb_override);
            gpu_free(&raw mut h_cpu_emb);
            gpu_free(&raw mut h_gpu_emb);

            // Regression check 2: near-identical prompts yield correlated last-token hidden states.
            let mut h_s1 = Buf::default();
            let mut h_s2 = Buf::default();
            let mut n_s1: c_int = 0;
            let mut n_s2: c_int = 0;
            let ok_s1 = minimax_h3_text_encoder_encode_prompt(
                enc,
                c"The cat sat quietly on the warm wooden mat.".as_ptr(),
                slot,
                &raw mut h_s1,
                &raw mut n_s1,
                ptr::null(),
            );
            let ok_s2 = minimax_h3_text_encoder_encode_prompt(
                enc,
                c"The dog sat quietly on the warm wooden mat.".as_ptr(),
                slot,
                &raw mut h_s2,
                &raw mut n_s2,
                ptr::null(),
            );
            let mut cos_sim = 0.0f64;
            if ok_s1 != 0 && ok_s2 != 0 && n_s1 > 0 && n_s1 == n_s2 {
                let off = ((n_s1 - 1) as usize) * TEXT_DIM;
                let a = core::slice::from_raw_parts(h_s1.ptr.cast::<f32>().add(off), TEXT_DIM);
                let b = core::slice::from_raw_parts(h_s2.ptr.cast::<f32>().add(off), TEXT_DIM);
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&x, &y) in a.iter().zip(b) {
                    let dx = f64::from(x);
                    let dy = f64::from(y);
                    dot += dx * dy;
                    na += dx * dx;
                    nb += dy * dy;
                }
                if na > 0.0 && nb > 0.0 {
                    cos_sim = dot / (na * nb).sqrt();
                }
            }
            println!("near-duplicate prompt last-token cosine similarity: {cos_sim:.4}");
            checks.check(
                ok_s1 != 0 && ok_s2 != 0 && cos_sim > MIN_NEAR_DUP_COS_SIM,
                "near-identical prompts produce correlated layer-49 hidden states",
            );
            gpu_free(&raw mut h_s2);
            gpu_free(&raw mut h_s1);
            gpu_free(&raw mut hidden2);
            gpu_free(&raw mut hidden);
            minimax_h3_text_encoder_close(enc);
        }
        checks.finish();
    });
}

/// Tests MiniMax-H3-Image's FP16 2D ViT VAE decoder and causal CNN encoder.
///
/// Ports `tests/model/minimax_h3_image_vae.c`.
///
/// Required env var: `EREMITE_MINIMAX_H3_IMAGE_VAE` (or `EREMITE_MINIMAX_H3_VAE`).
/// Optional env var: `EREMITE_MINIMAX_H3_REF_IMAGE` (for real-photo round-trip PSNR).
#[test]
#[ignore = "requires local checkpoint"]
fn model_minimax_h3_image_vae() {
    let Some(weights) = require_env_any(IMAGE_VAE_ENVS) else {
        return;
    };
    let ref_path = opt_env("EREMITE_MINIMAX_H3_REF_IMAGE");
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_weights = to_cstring(&weights);

        // SAFETY: Runs image VAE encode/decode calls with owned Rust buffers and frees C outputs.
        unsafe {
            let memory = memory_new();
            let mut account = MemoryAccount::default();
            memory_account_init(memory, &raw mut account, c"minimax-h3-vae-test".as_ptr(), 0);
            let gpu = compile_embedded_gpu();

            let vae = minimax_h3_image_vae_open(gpu, &raw mut account, c_weights.as_ptr());
            println!(
                "required decoder weights: {:.2} MiB",
                (minimax_h3_image_vae_required_bytes(vae) as f64) / MIB_BYTES
            );
            let t0 = monotonic_seconds();
            let loaded = minimax_h3_image_vae_load(vae);
            println!(
                "loaded in {:.1} ms (resident {:.2} MiB)",
                (monotonic_seconds() - t0) * MS_PER_SEC,
                (minimax_h3_image_vae_resident_bytes(vae) as f64) / MIB_BYTES
            );
            checks.check(loaded != 0, "MiniMax-H3-Image VAE decoder loads cleanly");

            // Single-tile decode (16x16 latent -> 256x256 RGB) + determinism check.
            let h1 = 16usize;
            let w1 = 16usize;
            let mut z1 = vec![0.0f32; VAE_CHANNELS * h1 * w1];
            fill_smooth_latent(&mut z1, h1, w1);
            let rgb1_bytes = (h1 * VAE_STRIDE) * (w1 * VAE_STRIDE) * RGB_CHANNELS;
            let mut rgb1 = vec![0u8; rgb1_bytes];
            let mut rgb1b = vec![0u8; rgb1_bytes];
            let t1 = monotonic_seconds();
            let ok1 = minimax_h3_image_vae_decode(
                vae,
                z1.as_ptr(),
                h1 as c_int,
                w1 as c_int,
                rgb1.as_mut_ptr(),
                ptr::null(),
            );
            println!(
                "decoded 256x256 (1 tile) in {:.1} ms",
                (monotonic_seconds() - t1) * MS_PER_SEC
            );
            let ok1b = minimax_h3_image_vae_decode(
                vae,
                z1.as_ptr(),
                h1 as c_int,
                w1 as c_int,
                rgb1b.as_mut_ptr(),
                ptr::null(),
            );
            let min_v = rgb1.iter().copied().min().unwrap_or(255);
            let max_v = rgb1.iter().copied().max().unwrap_or(0);
            println!("256x256 pixel range: [{min_v}, {max_v}]");
            checks.check(
                ok1 != 0 && ok1b != 0 && rgb1 == rgb1b && max_v > min_v,
                "256x256 VAE decode is deterministic and spans non-trivial RGB values",
            );

            let mut png_len: usize = 0;
            let mut err: *const c_char = ptr::null();
            let png = image_encode_png(
                rgb1.as_ptr(),
                (w1 * VAE_STRIDE) as c_int,
                (h1 * VAE_STRIDE) as c_int,
                &raw mut png_len,
                &raw mut err,
            );
            checks.check(
                !png.is_null() && png_len > 0 && err.is_null(),
                "decoded VAE image encodes cleanly to PNG",
            );
            libc::free(png.cast::<c_void>());

            // Full 1024x1024 multi-tile decode seam check on constant zero latent.
            let h2 = 64usize;
            let w2 = 64usize;
            let z2 = vec![0.0f32; VAE_CHANNELS * h2 * w2];
            let width2 = w2 * VAE_STRIDE;
            let height2 = h2 * VAE_STRIDE;
            let mut rgb2 = vec![0u8; width2 * height2 * RGB_CHANNELS];
            let t2 = monotonic_seconds();
            let ok2 = minimax_h3_image_vae_decode(
                vae,
                z2.as_ptr(),
                h2 as c_int,
                w2 as c_int,
                rgb2.as_mut_ptr(),
                ptr::null(),
            );
            println!(
                "decoded 1024x1024 (25 tiles) in {:.1} ms",
                (monotonic_seconds() - t2) * MS_PER_SEC
            );
            let cols = [185usize, 191, 224, 255, 511];
            let mut max_seam_diff = 0.0f64;
            for col in cols {
                let mut step = 0.0f64;
                for y in 0..height2 {
                    let a_off = (y * width2 + col) * RGB_CHANNELS;
                    let b_off = (y * width2 + col + 1) * RGB_CHANNELS;
                    for c in 0..RGB_CHANNELS {
                        step += f64::from(
                            i32::from(rgb2[a_off + c]).abs_diff(i32::from(rgb2[b_off + c])),
                        );
                    }
                }
                step /= (height2 * RGB_CHANNELS) as f64;
                println!(
                    "1024x1024 mean pixel step at x={col}->{}: {step:.2}",
                    col + 1
                );
                if (col == 191 || col == 255) && step > max_seam_diff {
                    max_seam_diff = step;
                }
            }
            checks.check(
                ok2 != 0 && max_seam_diff < IVAE_MAX_SEAM_DIFF,
                "1024x1024 tiled VAE decode blends smoothly across tile seams",
            );

            // Single-frame 3D causal CNN encoder load and 512x512 tiled round-trip.
            println!(
                "required encoder weights: {:.2} MiB",
                (minimax_h3_image_vae_encoder_required_bytes(vae) as f64) / MIB_BYTES
            );
            let te0 = monotonic_seconds();
            let enc_loaded = minimax_h3_image_vae_load_encoder(vae);
            println!(
                "encoder loaded in {:.1} ms (resident {:.2} MiB)",
                (monotonic_seconds() - te0) * MS_PER_SEC,
                (minimax_h3_image_vae_encoder_resident_bytes(vae) as f64) / MIB_BYTES
            );
            checks.check(
                enc_loaded != 0,
                "MiniMax-H3-Image VAE encoder loads cleanly",
            );

            let rt_w = 512usize;
            let rt_h = 512usize;
            let rt_lw = rt_w / VAE_STRIDE;
            let rt_lh = rt_h / VAE_STRIDE;
            let mut rt_in = vec![0u8; rt_w * rt_h * RGB_CHANNELS];
            let mut rt_out = vec![0u8; rt_w * rt_h * RGB_CHANNELS];
            let mut rt_z1 = vec![0.0f32; VAE_CHANNELS * rt_lh * rt_lw];
            let mut rt_z2 = vec![0.0f32; VAE_CHANNELS * rt_lh * rt_lw];
            fill_image_vae_pattern(&mut rt_in, rt_w, rt_h);

            let te1 = monotonic_seconds();
            let ok_e1 = minimax_h3_image_vae_encode(
                vae,
                rt_in.as_ptr(),
                rt_w as c_int,
                rt_h as c_int,
                rt_z1.as_mut_ptr(),
                ptr::null(),
            );
            println!(
                "encoded 512x512 (9 tiles) in {:.1} ms",
                (monotonic_seconds() - te1) * MS_PER_SEC
            );
            let ok_e2 = minimax_h3_image_vae_encode(
                vae,
                rt_in.as_ptr(),
                rt_w as c_int,
                rt_h as c_int,
                rt_z2.as_mut_ptr(),
                ptr::null(),
            );
            let ok_rt_dec = minimax_h3_image_vae_decode(
                vae,
                rt_z1.as_ptr(),
                rt_lh as c_int,
                rt_lw as c_int,
                rt_out.as_mut_ptr(),
                ptr::null(),
            );
            let psnr = rgb_psnr(&rt_in, &rt_out);
            println!("512x512 synthetic encode->decode PSNR: {psnr:.2} dB");
            checks.check(
                ok_e1 != 0 && ok_e2 != 0 && floats_bit_equal(&rt_z1, &rt_z2),
                "512x512 tiled VAE encode is bit-deterministic",
            );
            checks.check(
                ok_rt_dec != 0 && psnr > IVAE_MIN_SYNTH_PSNR,
                "512x512 VAE encode->decode round-trip preserves image (PSNR > 28 dB)",
            );

            // Optional real-photo round-trip check.
            if let Some(path) = &ref_path {
                let raw = fs::read(path).expect("read reference image");
                let mut dw: c_int = 0;
                let mut dh: c_int = 0;
                let mut ierr: *const c_char = ptr::null();
                let decoded = image_decode_rgb(
                    raw.as_ptr().cast::<c_void>(),
                    raw.len(),
                    &raw mut dw,
                    &raw mut dh,
                    &raw mut ierr,
                );
                checks.check(
                    !decoded.is_null() && ierr.is_null(),
                    "reference image decodes cleanly",
                );
                if !decoded.is_null() {
                    let rw = ((dw / MINIMAX_H3_VAE_SPATIAL_RATIO) * MINIMAX_H3_VAE_SPATIAL_RATIO)
                        .max(MINIMAX_H3_VAE_SPATIAL_RATIO);
                    let rh = ((dh / MINIMAX_H3_VAE_SPATIAL_RATIO) * MINIMAX_H3_VAE_SPATIAL_RATIO)
                        .max(MINIMAX_H3_VAE_SPATIAL_RATIO);
                    let resized = image_resize_rgb_lanczos(decoded, dw, dh, rw, rh);
                    libc::free(decoded.cast::<c_void>());
                    let rlw = (rw as usize) / VAE_STRIDE;
                    let rlh = (rh as usize) / VAE_STRIDE;
                    let r_bytes = (rw as usize) * (rh as usize) * RGB_CHANNELS;
                    let mut rz = vec![0.0f32; VAE_CHANNELS * rlh * rlw];
                    let mut recon = vec![0u8; r_bytes];
                    let te_r = monotonic_seconds();
                    let ok_re = minimax_h3_image_vae_encode(
                        vae,
                        resized,
                        rw,
                        rh,
                        rz.as_mut_ptr(),
                        ptr::null(),
                    );
                    println!(
                        "encoded {rw}x{rh} reference image in {:.1} ms",
                        (monotonic_seconds() - te_r) * MS_PER_SEC
                    );
                    let ok_rd = minimax_h3_image_vae_decode(
                        vae,
                        rz.as_ptr(),
                        rlh as c_int,
                        rlw as c_int,
                        recon.as_mut_ptr(),
                        ptr::null(),
                    );
                    let resized_slice = core::slice::from_raw_parts(resized, r_bytes);
                    let r_psnr = rgb_psnr(resized_slice, &recon);
                    println!("reference image ({rw}x{rh}) encode->decode PSNR: {r_psnr:.2} dB");
                    checks.check(
                        ok_re != 0 && ok_rd != 0 && r_psnr > IVAE_MIN_REF_PSNR,
                        "real reference image VAE round-trip PSNR > 26 dB",
                    );
                    libc::free(resized.cast::<c_void>());
                }
            }

            minimax_h3_image_vae_close(vae);
        }
        checks.finish();
    });
}

/// Tests end-to-end MiniMax-H3-Image text-to-image generation at 512x512 and 1024x1024.
///
/// Ports `tests/model/minimax_h3_t2i.c`.
///
/// Required env vars:
/// - `EREMITE_MINIMAX_H3_TEXT_ENCODER`
/// - `EREMITE_MINIMAX_H3_TOKENIZER`
/// - `EREMITE_MINIMAX_H3_IMAGE_DIT` (or `EREMITE_MINIMAX_H3_DIT`)
/// - `EREMITE_MINIMAX_H3_IMAGE_VAE` (or `EREMITE_MINIMAX_H3_VAE`)
///
/// Optional env vars:
/// - `EREMITE_MINIMAX_H3_PROMPT`: override default prompt text.
/// - `EREMITE_MINIMAX_H3_OUT`: write the generated 1024x1024 PNG to this path.
#[test]
#[ignore = "requires local checkpoint"]
fn model_minimax_h3_t2i() {
    let Some(te_path) = require_env("EREMITE_MINIMAX_H3_TEXT_ENCODER") else {
        return;
    };
    let Some(tok_path) = require_env("EREMITE_MINIMAX_H3_TOKENIZER") else {
        return;
    };
    let Some(dit_path) = require_env_any(IMAGE_DIT_ENVS) else {
        return;
    };
    let Some(vae_path) = require_env_any(IMAGE_VAE_ENVS) else {
        return;
    };
    let prompt = opt_env("EREMITE_MINIMAX_H3_PROMPT").unwrap_or_else(|| {
        "A red apple sitting on a clean white wooden table in soft morning sunlight.".to_owned()
    });
    let out_path = opt_env("EREMITE_MINIMAX_H3_OUT");
    let _guard = one_model();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_te = to_cstring(&te_path);
        let c_tok = to_cstring(&tok_path);
        let c_dit = to_cstring(&dit_path);
        let c_vae = to_cstring(&vae_path);
        let c_prompt = to_cstring(&prompt);

        // SAFETY: Runs MiniMax-H3 text encoder, DiT, and image VAE on owned buffers and frees all handles.
        unsafe {
            let memory = memory_new();
            let mut account = MemoryAccount::default();
            memory_account_init(memory, &raw mut account, c"minimax-h3-t2i-test".as_ptr(), 0);
            let shared = memory_shared(memory);
            let gpu = compile_embedded_gpu();

            let t0 = monotonic_seconds();
            let te =
                minimax_h3_text_encoder_open(gpu, &raw mut account, c_te.as_ptr(), c_tok.as_ptr());
            let dit = minimax_h3_dit_open(gpu, &raw mut account, c_dit.as_ptr());
            let vae = minimax_h3_image_vae_open(gpu, &raw mut account, c_vae.as_ptr());
            checks.check(
                minimax_h3_dit_pdd_steps(dit) == EXPECTED_PDD_STEPS,
                "DiT checkpoint configures 6 PDD steps",
            );

            let te_gib = (minimax_h3_text_encoder_required_bytes(te) as f64) / GIB_BYTES;
            let dit_gib = (minimax_h3_dit_required_bytes(dit) as f64) / GIB_BYTES;
            let vae_gib = (minimax_h3_image_vae_required_bytes(vae) as f64) / GIB_BYTES;
            println!(
                "required weights: text={te_gib:.2} GiB, dit={dit_gib:.2} GiB, vae={vae_gib:.2} GiB, total={:.2} GiB",
                te_gib + dit_gib + vae_gib
            );

            let ok_load = minimax_h3_text_encoder_load(te) != 0
                && minimax_h3_dit_load(dit) != 0
                && minimax_h3_image_vae_load(vae) != 0;
            let res_gib = ((minimax_h3_text_encoder_resident_bytes(te)
                + minimax_h3_dit_resident_bytes(dit)
                + minimax_h3_image_vae_resident_bytes(vae)) as f64)
                / GIB_BYTES;
            println!(
                "all three models loaded in {:.2} s (resident {res_gib:.2} GiB)",
                monotonic_seconds() - t0
            );
            checks.check(
                ok_load,
                "text encoder, DiT and VAE load together in full residence",
            );

            let t_enc = monotonic_seconds();
            let mut text_hidden = Buf::default();
            let mut text_len: c_int = 0;
            let ok_enc = minimax_h3_text_encoder_encode_prompt(
                te,
                c_prompt.as_ptr(),
                shared,
                &raw mut text_hidden,
                &raw mut text_len,
                ptr::null(),
            );
            println!(
                "text encode ({text_len} tokens): {:.1} ms",
                (monotonic_seconds() - t_enc) * MS_PER_SEC
            );
            checks.check(
                ok_enc != 0 && text_len > 0,
                "prompt encodes to Qwen3-VL layer-49 states",
            );

            // 512x512 determinism check.
            let h512 = 32usize;
            let w512 = 32usize;
            let lat512_n = VAE_CHANNELS * h512 * w512;
            let mut z512_a = vec![0.0f32; lat512_n];
            let mut z512_b = vec![0.0f32; lat512_n];
            let t_s1 = monotonic_seconds();
            let ok_s1 = minimax_h3_dit_sample(
                dit,
                &raw const text_hidden,
                text_len,
                ptr::null(),
                ptr::null(),
                0,
                h512 as c_int,
                w512 as c_int,
                42,
                z512_a.as_mut_ptr(),
                ptr::null(),
            );
            println!("DiT 512x512 (6 steps): {:.2} s", monotonic_seconds() - t_s1);
            let ok_s2 = minimax_h3_dit_sample(
                dit,
                &raw const text_hidden,
                text_len,
                ptr::null(),
                ptr::null(),
                0,
                h512 as c_int,
                w512 as c_int,
                42,
                z512_b.as_mut_ptr(),
                ptr::null(),
            );
            let stats512 = latent_stats(&z512_a);
            let (mean512, std512) = stats512.unwrap_or((0.0, 0.0));
            println!("512x512 latent stats: mean={mean512:.4} std={std512:.4}");
            checks.check(
                ok_s1 != 0
                    && ok_s2 != 0
                    && stats512.is_some()
                    && floats_bit_equal(&z512_a, &z512_b),
                "512x512 DiT sampling is finite and bit-deterministic for a fixed seed",
            );
            checks.check(
                std512 > 0.2 && std512 < 5.0,
                "512x512 DiT latent has plausible normalized spread",
            );

            let px512_w = w512 * VAE_STRIDE;
            let px512_h = h512 * VAE_STRIDE;
            let mut rgb512 = vec![0u8; px512_w * px512_h * RGB_CHANNELS];
            let t_v1 = monotonic_seconds();
            let ok_v1 = minimax_h3_image_vae_decode(
                vae,
                z512_a.as_ptr(),
                h512 as c_int,
                w512 as c_int,
                rgb512.as_mut_ptr(),
                ptr::null(),
            );
            println!(
                "VAE decode 512x512: {:.1} ms",
                (monotonic_seconds() - t_v1) * MS_PER_SEC
            );
            let (std_px512, step_px512) = image_stats(&rgb512, px512_w, px512_h);
            println!("512x512 image stats: pixel_std={std_px512:.2} mean_adj_step={step_px512:.2}");
            checks.check(
                ok_v1 != 0 && std_px512 > 15.0 && step_px512 < 25.0,
                "512x512 decoded image has natural contrast and smooth local pixels",
            );

            // Semantic prompt-following check (red vs blue wall, fixed seed).
            let mut red_h = Buf::default();
            let mut blue_h = Buf::default();
            let mut red_len: c_int = 0;
            let mut blue_len: c_int = 0;
            let ok_red = minimax_h3_text_encoder_encode_prompt(
                te,
                c"A vibrant crimson red wall filling the entire frame, solid bright red color."
                    .as_ptr(),
                shared,
                &raw mut red_h,
                &raw mut red_len,
                ptr::null(),
            ) != 0
                && minimax_h3_dit_sample(
                    dit,
                    &raw const red_h,
                    red_len,
                    ptr::null(),
                    ptr::null(),
                    0,
                    h512 as c_int,
                    w512 as c_int,
                    7,
                    z512_a.as_mut_ptr(),
                    ptr::null(),
                ) != 0
                && minimax_h3_image_vae_decode(
                    vae,
                    z512_a.as_ptr(),
                    h512 as c_int,
                    w512 as c_int,
                    rgb512.as_mut_ptr(),
                    ptr::null(),
                ) != 0;
            let red_rgb = if ok_red { mean_rgb(&rgb512) } else { [0.0; 3] };

            let ok_blue = minimax_h3_text_encoder_encode_prompt(
                te,
                c"A vibrant deep sapphire blue wall filling the entire frame, solid bright blue color."
                    .as_ptr(),
                shared,
                &raw mut blue_h,
                &raw mut blue_len,
                ptr::null(),
            ) != 0
                && minimax_h3_dit_sample(
                    dit,
                    &raw const blue_h,
                    blue_len,
                    ptr::null(),
                    ptr::null(),
                    0,
                    h512 as c_int,
                    w512 as c_int,
                    7,
                    z512_a.as_mut_ptr(),
                    ptr::null(),
                ) != 0
                && minimax_h3_image_vae_decode(
                    vae,
                    z512_a.as_ptr(),
                    h512 as c_int,
                    w512 as c_int,
                    rgb512.as_mut_ptr(),
                    ptr::null(),
                ) != 0;
            let blue_rgb = if ok_blue { mean_rgb(&rgb512) } else { [0.0; 3] };
            println!(
                "red prompt mean RGB=({:.1}, {:.1}, {:.1}), blue prompt mean RGB=({:.1}, {:.1}, {:.1})",
                red_rgb[0], red_rgb[1], red_rgb[2], blue_rgb[0], blue_rgb[1], blue_rgb[2]
            );
            checks.check(
                ok_red
                    && ok_blue
                    && red_rgb[0] > red_rgb[2] + 30.0
                    && blue_rgb[2] > blue_rgb[0] + 30.0,
                "end-to-end T2I follows red vs blue prompt conditioning",
            );
            gpu_free(&raw mut blue_h);
            gpu_free(&raw mut red_h);

            // 1024x1024 full-resolution sampling + decode + PNG encode.
            let h1024 = 64usize;
            let w1024 = 64usize;
            let mut z1024 = vec![0.0f32; VAE_CHANNELS * h1024 * w1024];
            let t_s3 = monotonic_seconds();
            let ok_s3 = minimax_h3_dit_sample(
                dit,
                &raw const text_hidden,
                text_len,
                ptr::null(),
                ptr::null(),
                0,
                h1024 as c_int,
                w1024 as c_int,
                42,
                z1024.as_mut_ptr(),
                ptr::null(),
            );
            println!(
                "DiT 1024x1024 (6 steps): {:.2} s",
                monotonic_seconds() - t_s3
            );
            let stats1024 = latent_stats(&z1024);
            let (mean1024, std1024) = stats1024.unwrap_or((0.0, 0.0));
            println!("1024x1024 latent stats: mean={mean1024:.4} std={std1024:.4}");
            checks.check(
                ok_s3 != 0 && stats1024.is_some() && std1024 > 0.2 && std1024 < 5.0,
                "1024x1024 DiT sampling produces finite, well-scaled latents",
            );

            let px1024_w = w1024 * VAE_STRIDE;
            let px1024_h = h1024 * VAE_STRIDE;
            let mut rgb1024 = vec![0u8; px1024_w * px1024_h * RGB_CHANNELS];
            let t_v2 = monotonic_seconds();
            let ok_v2 = minimax_h3_image_vae_decode(
                vae,
                z1024.as_ptr(),
                h1024 as c_int,
                w1024 as c_int,
                rgb1024.as_mut_ptr(),
                ptr::null(),
            );
            println!(
                "VAE decode 1024x1024: {:.1} ms",
                (monotonic_seconds() - t_v2) * MS_PER_SEC
            );
            let (std_px1024, step_px1024) = image_stats(&rgb1024, px1024_w, px1024_h);
            println!(
                "1024x1024 image stats: pixel_std={std_px1024:.2} mean_adj_step={step_px1024:.2}"
            );
            checks.check(
                ok_v2 != 0 && std_px1024 > 15.0 && step_px1024 < 20.0,
                "1024x1024 decoded image has natural contrast and smooth local pixels",
            );

            let mut png_len: usize = 0;
            let mut err: *const c_char = ptr::null();
            let png = image_encode_png(
                rgb1024.as_ptr(),
                px1024_w as c_int,
                px1024_h as c_int,
                &raw mut png_len,
                &raw mut err,
            );
            checks.check(
                !png.is_null() && png_len > 0 && err.is_null(),
                "1024x1024 generated image encodes to PNG",
            );
            if let Some(path) = &out_path
                && !png.is_null()
            {
                let bytes = core::slice::from_raw_parts(png, png_len);
                fs::write(path, bytes).expect("write generated PNG");
                println!("wrote {path} ({png_len} bytes)");
            }
            libc::free(png.cast::<c_void>());

            gpu_free(&raw mut text_hidden);
            minimax_h3_image_vae_close(vae);
            minimax_h3_dit_close(dit);
            minimax_h3_text_encoder_close(te);
        }
        checks.finish();
    });
}

/// Tests MiniMax-H3 Video T2VA + FL2VA (or REF2VA) generation, MP4 decode, and counter separation.
///
/// Ports `tests/model/minimax_h3_video.c`.
///
/// Required env vars:
/// - `EREMITE_MINIMAX_H3_VIDEO_MODEL_DIR`
/// - `EREMITE_MINIMAX_H3_TEXT_ENCODER`
/// - `EREMITE_MINIMAX_H3_VIDEO_DIT`
/// - `EREMITE_MINIMAX_H3_VIDEO_VAE`
/// - `EREMITE_MINIMAX_H3_AUDIO_VAE`
///
/// Optional env vars:
/// - `EREMITE_MINIMAX_H3_VIDEO_LORA`: BF16 LoRA safetensors path.
/// - `EREMITE_MINIMAX_H3_VIDEO_STEPS`: integer step count (default `4`).
/// - `EREMITE_MINIMAX_H3_VIDEO_VARIANT`: `"fl2va"` (default) or `"ref2va"`.
#[test]
#[ignore = "requires local checkpoint"]
fn model_minimax_h3_video() {
    let Some(model_dir) = require_env("EREMITE_MINIMAX_H3_VIDEO_MODEL_DIR") else {
        return;
    };
    let Some(text_enc) = require_env("EREMITE_MINIMAX_H3_TEXT_ENCODER") else {
        return;
    };
    let Some(dit_path) = require_env("EREMITE_MINIMAX_H3_VIDEO_DIT") else {
        return;
    };
    let Some(vvae_path) = require_env("EREMITE_MINIMAX_H3_VIDEO_VAE") else {
        return;
    };
    let Some(avae_path) = require_env("EREMITE_MINIMAX_H3_AUDIO_VAE") else {
        return;
    };
    let lora_path = opt_env("EREMITE_MINIMAX_H3_VIDEO_LORA");
    let steps = opt_env_i32("EREMITE_MINIMAX_H3_VIDEO_STEPS", VID_DEFAULT_STEPS);
    let is_ref2va = opt_env("EREMITE_MINIMAX_H3_VIDEO_VARIANT").as_deref() == Some("ref2va");
    let _guard = one_model();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&model_dir);
        let c_te = to_cstring(&text_enc);
        let c_dit = to_cstring(&dit_path);
        let c_vvae = to_cstring(&vvae_path);
        let c_avae = to_cstring(&avae_path);
        let c_lora = lora_path.as_deref().map(to_cstring);

        let mut opt = zeroed_options();
        opt.ctx = VID_MODEL_CTX;
        opt.dump_fd = -1;
        opt.routes_fd = -1;
        opt.quiet = 0;
        opt.family.minimax_h3_video = MinimaxH3VideoOptions {
            text_encoder: c_te.as_ptr(),
            dit: c_dit.as_ptr(),
            vae: c_vvae.as_ptr(),
            audio_vae: c_avae.as_ptr(),
            lora: c_lora.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
            lora_strength: 1.0,
            default_steps: steps,
            shift_video: 12.0,
            shift_audio: 3.0,
            variant: if is_ref2va {
                VideoVariant::Ref2va
            } else {
                VideoVariant::Fl2va
            },
        };

        // SAFETY: Opens MiniMax-H3 Video model via `model_open`, runs generation, and frees all MP4 buffers.
        unsafe {
            let memory = memory_new();
            let gpu = compile_embedded_gpu();
            let t0 = monotonic_seconds();
            let model = model_open(memory, gpu, c_dir.as_ptr(), &raw const opt);
            checks.check(!model.is_null(), "MiniMax-H3 Video model opened and loaded");
            if model.is_null() {
                checks.finish();
                return;
            }
            println!(
                "loaded MiniMax-H3 Video ({}) in {:.2} s",
                if is_ref2va { "ref2va" } else { "fl2va" },
                monotonic_seconds() - t0
            );
            let ops = &*(*model).ops;
            let gen_video = ops.generate_video.expect("generate_video callback");
            let read_counters = ops.read_counters.expect("read_counters callback");

            if is_ref2va {
                let img = make_test_first_frame_png(256, 256);
                let vid = make_test_ref_video_mp4(256, 160);
                let ref_imgs = [VideoMediaInput {
                    data: img.as_ptr(),
                    len: img.len(),
                }];
                let ref_vids = [VideoMediaInput {
                    data: vid.as_ptr(),
                    len: vid.len(),
                }];
                let mut ref_req = empty_video_request(
                    c"A cinematic shot featuring <Picture 1> moving smoothly as in <Video 1> with matching soundtrack from <Audio 1>."
                        .as_ptr(),
                    steps,
                    VID_SEED_T2VA,
                );
                ref_req.ref_images = ref_imgs.as_ptr();
                ref_req.ref_image_count = 1;
                ref_req.ref_videos = ref_vids.as_ptr();
                ref_req.ref_video_count = 1;
                let mut res = empty_video_result();
                let ok = gen_video(&raw const ref_req, ptr::null(), ptr::null(), &raw mut res);
                checks.check(
                    ok != 0 && !res.data.is_null() && res.len > 0,
                    "REF2VA produced MP4 bytes with ref image, video and audio",
                );
                if ok == 0 {
                    eprintln!("REF2VA error: {}", buf_cstr_lossy(&res.error));
                }
                println!(
                    "REF2VA: {} bytes MP4, {} prompt tokens, prefill {:.2} s, video {:.2} s",
                    res.len, res.prompt_tokens, res.prefill_seconds, res.video_seconds
                );
                if ok != 0 && !res.data.is_null() {
                    let mut dec = VideoDecoded::default();
                    let mut derr: *const c_char = ptr::null();
                    let dok = video_decode_mp4_bounded(
                        res.data.cast::<c_void>(),
                        res.len,
                        VID_FPS,
                        VID_AUDIO_SR,
                        ptr::null(),
                        &raw mut dec,
                        &raw mut derr,
                    );
                    let std = if dok != 0 && !dec.rgb.is_null() {
                        let count = (dec.frame_count as usize)
                            * (dec.width as usize)
                            * (dec.height as usize)
                            * RGB_CHANNELS;
                        rgb_stddev(core::slice::from_raw_parts(dec.rgb, count))
                    } else {
                        0.0
                    };
                    let arms = if dok != 0 && !dec.audio_pcm.is_null() && dec.audio_samples > 0 {
                        rms_f32(core::slice::from_raw_parts(
                            dec.audio_pcm,
                            (dec.audio_samples as usize) * 2,
                        ))
                    } else {
                        0.0
                    };
                    println!(
                        "REF2VA decoded: {} frames (rgb std {std:.1}), {} audio samples (rms {arms:.4})",
                        dec.frame_count, dec.audio_samples
                    );
                    checks.check(
                        dok != 0
                            && dec.frame_count == VID_TEST_FRAMES
                            && std > VID_MIN_RGB_STD
                            && arms > VID_MIN_AUDIO_RMS,
                        "REF2VA MP4 decodes cleanly with non-trivial video and audio",
                    );
                    video_decoded_free(&raw mut dec);
                }
                let mut c = ModelCounters::default();
                read_counters(&raw mut c);
                checks.check(
                    c.decode_rows == 0
                        && c.generated_videos == 1
                        && c.video_steps == (steps as u64)
                        && c.prefill_rows == (res.prompt_tokens as u64),
                    "REF2VA counters strictly separate prefill and video generation",
                );
                libc::free(res.data.cast::<c_void>());
                checks.finish();
                println!("minimax_h3_video (ref2va): all checks passed");
                return;
            }

            // 1. T2VA generation.
            let t2va = empty_video_request(
                c"A golden retriever running across a sunny green meadow, barking happily with birds chirping in the background."
                    .as_ptr(),
                steps,
                VID_SEED_T2VA,
            );
            let mut res1 = empty_video_result();
            let ok1 = gen_video(&raw const t2va, ptr::null(), ptr::null(), &raw mut res1);
            checks.check(
                ok1 != 0 && !res1.data.is_null() && res1.len > 0,
                "T2VA produced MP4 bytes",
            );
            if ok1 == 0 {
                eprintln!("T2VA error: {}", buf_cstr_lossy(&res1.error));
            }
            checks.check(
                res1.width == VID_TEST_W
                    && res1.height == VID_TEST_H
                    && res1.frames == VID_TEST_FRAMES
                    && res1.fps == VID_FPS,
                "T2VA output geometry matches 512x288 22 frames @ 24 fps",
            );
            checks.check(
                res1.prompt_tokens > 0 && res1.prefill_seconds > 0.0 && res1.video_seconds > 0.0,
                "T2VA reports separate prompt tokens, prefill_seconds and video_seconds",
            );
            println!(
                "T2VA: {} bytes MP4, {} prompt tokens, prefill {:.2} s, video {:.2} s",
                res1.len, res1.prompt_tokens, res1.prefill_seconds, res1.video_seconds
            );
            if ok1 != 0 && !res1.data.is_null() {
                let mut dec = VideoDecoded::default();
                let mut derr: *const c_char = ptr::null();
                let dok = video_decode_mp4_bounded(
                    res1.data.cast::<c_void>(),
                    res1.len,
                    VID_FPS,
                    VID_AUDIO_SR,
                    ptr::null(),
                    &raw mut dec,
                    &raw mut derr,
                );
                checks.check(
                    dok != 0
                        && dec.frame_count == VID_TEST_FRAMES
                        && dec.width == VID_TEST_W
                        && dec.height == VID_TEST_H,
                    "T2VA MP4 decodes cleanly back to 22 RGB frames",
                );
                let std = if dok != 0 && !dec.rgb.is_null() {
                    let count = (dec.frame_count as usize)
                        * (dec.width as usize)
                        * (dec.height as usize)
                        * RGB_CHANNELS;
                    rgb_stddev(core::slice::from_raw_parts(dec.rgb, count))
                } else {
                    0.0
                };
                let arms = if dok != 0 && !dec.audio_pcm.is_null() && dec.audio_samples > 0 {
                    rms_f32(core::slice::from_raw_parts(
                        dec.audio_pcm,
                        (dec.audio_samples as usize) * 2,
                    ))
                } else {
                    0.0
                };
                println!(
                    "T2VA decoded: {} frames (rgb std {std:.1}), {} audio samples (rms {arms:.4})",
                    dec.frame_count, dec.audio_samples
                );
                checks.check(
                    std > VID_MIN_RGB_STD,
                    "T2VA decoded RGB frames have non-trivial visual detail",
                );
                checks.check(
                    !dec.audio_pcm.is_null()
                        && dec.audio_samples > VID_MIN_AUDIO_SAMPLES
                        && arms > VID_MIN_AUDIO_RMS,
                    "T2VA decoded stereo AAC track has non-silent audio",
                );
                video_decoded_free(&raw mut dec);
            }
            let t2va_tokens = res1.prompt_tokens;
            libc::free(res1.data.cast::<c_void>());

            // 2. FL2VA generation with a synthetic first frame.
            let png = make_test_first_frame_png(VID_TEST_W as usize, VID_TEST_H as usize);
            let mut fl2va = empty_video_request(
                c"Camera slowly zooms forward as gentle wind blows.".as_ptr(),
                steps,
                VID_SEED_FL2VA,
            );
            fl2va.first_frame = VideoMediaInput {
                data: png.as_ptr(),
                len: png.len(),
            };
            let mut res2 = empty_video_result();
            let ok2 = gen_video(&raw const fl2va, ptr::null(), ptr::null(), &raw mut res2);
            checks.check(
                ok2 != 0 && !res2.data.is_null() && res2.len > 0,
                "FL2VA produced MP4 bytes",
            );
            if ok2 == 0 {
                eprintln!("FL2VA error: {}", buf_cstr_lossy(&res2.error));
            }
            checks.check(
                res2.prompt_tokens > t2va_tokens,
                "FL2VA prompt_tokens includes Qwen3-VL first-frame vision tokens",
            );
            println!(
                "FL2VA: {} bytes MP4, {} prompt tokens, prefill {:.2} s, video {:.2} s",
                res2.len, res2.prompt_tokens, res2.prefill_seconds, res2.video_seconds
            );
            if ok2 != 0 && !res2.data.is_null() {
                let mut dec = VideoDecoded::default();
                let mut derr: *const c_char = ptr::null();
                let dok = video_decode_mp4_bounded(
                    res2.data.cast::<c_void>(),
                    res2.len,
                    VID_FPS,
                    VID_AUDIO_SR,
                    ptr::null(),
                    &raw mut dec,
                    &raw mut derr,
                );
                checks.check(
                    dok != 0 && dec.frame_count == VID_TEST_FRAMES,
                    "FL2VA MP4 decodes cleanly back to 22 frames",
                );
                video_decoded_free(&raw mut dec);
            }
            let fl2va_tokens = res2.prompt_tokens;
            libc::free(res2.data.cast::<c_void>());

            // 3. Strict separation of prefill vs video generation counters.
            let mut c = ModelCounters::default();
            read_counters(&raw mut c);
            checks.check(
                c.decode_rows == 0 && c.decode_seconds.abs() <= 0.0,
                "video generation never increments token decode counters",
            );
            checks.check(
                c.prefill_rows == ((t2va_tokens + fl2va_tokens) as u64),
                "prefill_rows equals exact Qwen3-VL text+vision tokens",
            );
            checks.check(
                c.generated_videos == 2
                    && c.video_steps == ((steps * 2) as u64)
                    && c.video_seconds > 0.0
                    && c.video_stage == VideoStage::None as c_int,
                "video counters record 2 generated videos, exact denoising steps and idle stage",
            );
        }
        checks.finish();
        println!("minimax_h3_video: all checks passed");
    });
}

/// Tests end-to-end MiniMax-H3-Image reference image editing and color lighting instruction following.
///
/// Ports `tests/model/minimax_h3_edit.c`.
///
/// Required env vars:
/// - `EREMITE_MINIMAX_H3_TEXT_ENCODER`
/// - `EREMITE_MINIMAX_H3_TOKENIZER`
/// - `EREMITE_MINIMAX_H3_IMAGE_DIT` (or `EREMITE_MINIMAX_H3_DIT`)
/// - `EREMITE_MINIMAX_H3_IMAGE_VAE` (or `EREMITE_MINIMAX_H3_VAE`)
/// - `EREMITE_MINIMAX_H3_REF_IMAGE`
///
/// Optional env vars:
/// - `EREMITE_MINIMAX_H3_PROMPT`: override default preservation prompt.
/// - `EREMITE_MINIMAX_H3_OUT`: write the edited 1024x1024 PNG to this path.
#[test]
#[ignore = "requires local checkpoint"]
fn model_minimax_h3_edit() {
    let Some(te_path) = require_env("EREMITE_MINIMAX_H3_TEXT_ENCODER") else {
        return;
    };
    let Some(tok_path) = require_env("EREMITE_MINIMAX_H3_TOKENIZER") else {
        return;
    };
    let Some(dit_path) = require_env_any(IMAGE_DIT_ENVS) else {
        return;
    };
    let Some(vae_path) = require_env_any(IMAGE_VAE_ENVS) else {
        return;
    };
    let Some(ref_path) = require_env("EREMITE_MINIMAX_H3_REF_IMAGE") else {
        return;
    };
    let prompt = opt_env("EREMITE_MINIMAX_H3_PROMPT").unwrap_or_else(|| {
        "Keep the exact scene, composition, and subjects of <Picture 1> unchanged.".to_owned()
    });
    let out_path = opt_env("EREMITE_MINIMAX_H3_OUT");
    let _guard = one_model();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let raw_ref = fs::read(&ref_path).expect("read reference image");
        let c_te = to_cstring(&te_path);
        let c_tok = to_cstring(&tok_path);
        let c_dit = to_cstring(&dit_path);
        let c_vae = to_cstring(&vae_path);
        let c_prompt = to_cstring(&prompt);

        // SAFETY: Manages decoded RGB buffers, GPU handles, and multimodal encoder outputs cleanly.
        unsafe {
            let mut ref_w: c_int = 0;
            let mut ref_h: c_int = 0;
            let mut ierr: *const c_char = ptr::null();
            let ref_rgb = image_decode_rgb(
                raw_ref.as_ptr().cast::<c_void>(),
                raw_ref.len(),
                &raw mut ref_w,
                &raw mut ref_h,
                &raw mut ierr,
            );
            checks.check(
                !ref_rgb.is_null() && ierr.is_null(),
                "reference image decodes cleanly",
            );
            if ref_rgb.is_null() {
                checks.finish();
                return;
            }

            let memory = memory_new();
            let mut account = MemoryAccount::default();
            memory_account_init(
                memory,
                &raw mut account,
                c"minimax-h3-edit-test".as_ptr(),
                0,
            );
            let shared = memory_shared(memory);
            let gpu = compile_embedded_gpu();

            let t0 = monotonic_seconds();
            let te =
                minimax_h3_text_encoder_open(gpu, &raw mut account, c_te.as_ptr(), c_tok.as_ptr());
            let vis = minimax_h3_vision_encoder_open(te, &raw mut account);

            // Sanity-check vision tower output alone first.
            let mut vw: c_int = 0;
            let mut vh: c_int = 0;
            minimax_h3_vision_ref_size(ref_w, ref_h, &raw mut vw, &raw mut vh);
            let vrgb = if vw == ref_w && vh == ref_h {
                ref_rgb
            } else {
                image_resize_rgb_lanczos(ref_rgb, ref_w, ref_h, vw, vh)
            };
            let mut vm = Buf::default();
            let mut vds = [Buf::default(); DEEPSTACK_LAYERS];
            let mut vgh: c_int = 0;
            let mut vgw: c_int = 0;
            let ok_v = minimax_h3_vision_encoder_encode_image(
                vis,
                vrgb,
                vw,
                vh,
                shared,
                &raw mut vm,
                vds.as_mut_ptr(),
                &raw mut vgh,
                &raw mut vgw,
                ptr::null(),
            );
            if vrgb != ref_rgb {
                libc::free(vrgb.cast::<c_void>());
            }
            let mut mnans = 0usize;
            let mut d0nans = 0usize;
            let mut mmx = 0.0f32;
            let mut d0mx = 0.0f32;
            if ok_v != 0 {
                let vn = ((vgh / 2) as usize) * ((vgw / 2) as usize) * TEXT_DIM;
                let mp = core::slice::from_raw_parts(vm.ptr.cast::<f32>(), vn);
                let d0 = core::slice::from_raw_parts(vds[0].ptr.cast::<f32>(), vn);
                for (&m_val, &d_val) in mp.iter().zip(d0) {
                    if !m_val.is_finite() {
                        mnans += 1;
                    } else {
                        mmx = mmx.max(m_val.abs());
                    }
                    if !d_val.is_finite() {
                        d0nans += 1;
                    } else {
                        d0mx = d0mx.max(d_val.abs());
                    }
                }
                println!(
                    "vision alone ({vgw}x{vgh}): merged nans={mnans} max={mmx:.4}; ds0 nans={d0nans} max={d0mx:.4}"
                );
            }
            gpu_free(&raw mut vm);
            for ds in &mut vds {
                gpu_free(ds);
            }
            checks.check(
                ok_v != 0 && mnans == 0 && d0nans == 0 && mmx > 0.1,
                "vision tower produces finite non-trivial merged and DeepStack features",
            );
            if ok_v == 0 || mnans > 0 || d0nans > 0 {
                libc::free(ref_rgb.cast::<c_void>());
                minimax_h3_vision_encoder_close(vis);
                minimax_h3_text_encoder_close(te);
                checks.finish();
                return;
            }

            let dit = minimax_h3_dit_open(gpu, &raw mut account, c_dit.as_ptr());
            let vae = minimax_h3_image_vae_open(gpu, &raw mut account, c_vae.as_ptr());

            let ok_load = minimax_h3_text_encoder_load(te) != 0
                && minimax_h3_vision_encoder_load(vis) != 0
                && minimax_h3_dit_load(dit) != 0
                && minimax_h3_image_vae_load(vae) != 0
                && minimax_h3_image_vae_load_encoder(vae) != 0;
            let vis_res = minimax_h3_vision_encoder_resident_bytes(vis);
            let total_res = minimax_h3_text_encoder_resident_bytes(te)
                + vis_res
                + minimax_h3_dit_resident_bytes(dit)
                + minimax_h3_image_vae_resident_bytes(vae)
                + minimax_h3_image_vae_encoder_resident_bytes(vae);
            println!(
                "all 5 weight groups loaded in {:.2} s (resident {:.2} GiB; vision={:.2} GiB)",
                monotonic_seconds() - t0,
                (total_res as f64) / GIB_BYTES,
                (vis_res as f64) / GIB_BYTES
            );
            checks.check(
                ok_load,
                "full editing stack loads together in full residence",
            );

            // Encode reference image with VAE encoder at its reference size.
            let mut vae_w: c_int = 0;
            let mut vae_h: c_int = 0;
            minimax_h3_vae_ref_size(ref_w, ref_h, &raw mut vae_w, &raw mut vae_h);
            let vae_rgb = if vae_w == ref_w && vae_h == ref_h {
                ref_rgb
            } else {
                image_resize_rgb_lanczos(ref_rgb, ref_w, ref_h, vae_w, vae_h)
            };
            let ref_lh = (vae_h as usize) / VAE_STRIDE;
            let ref_lw = (vae_w as usize) / VAE_STRIDE;
            let mut ref_lat = vec![0.0f32; VAE_CHANNELS * ref_lh * ref_lw];
            let t_ve = monotonic_seconds();
            let ok_ve = minimax_h3_image_vae_encode(
                vae,
                vae_rgb,
                vae_w,
                vae_h,
                ref_lat.as_mut_ptr(),
                ptr::null(),
            );
            println!(
                "VAE encode reference ({vae_w}x{vae_h} -> {ref_lw}x{ref_lh} lat): {:.1} ms",
                (monotonic_seconds() - t_ve) * MS_PER_SEC
            );
            checks.check(
                ok_ve != 0,
                "reference image encodes cleanly through VAE encoder",
            );
            let dit_ref = MinimaxH3RefLatent {
                latents: ref_lat.as_ptr(),
                h_lat: ref_lh as c_int,
                w_lat: ref_lw as c_int,
            };
            let vis_ref = MinimaxH3RefImage {
                rgb: ref_rgb,
                width: ref_w,
                height: ref_h,
            };

            // 1. Preserve-reference edit at 1024x1024.
            let t_mm = monotonic_seconds();
            let mut text_h = Buf::default();
            let mut seq_len: c_int = 0;
            let mut tags: *mut c_int = ptr::null_mut();
            let ok_mm = minimax_h3_encode_multimodal_prompt(
                te,
                vis,
                c_prompt.as_ptr(),
                &raw const vis_ref,
                1,
                shared,
                &raw mut text_h,
                &raw mut seq_len,
                &raw mut tags,
                ptr::null(),
            );
            println!(
                "multimodal encode ({seq_len} tokens): {:.2} s",
                monotonic_seconds() - t_mm
            );
            if ok_mm != 0 && seq_len > 4 {
                let hp = core::slice::from_raw_parts(
                    text_h.ptr.cast::<f32>(),
                    (seq_len as usize) * TEXT_DIM,
                );
                let mut nans = 0usize;
                let mut mx = 0.0f32;
                for &v in hp {
                    if !v.is_finite() {
                        nans += 1;
                    } else {
                        mx = mx.max(v.abs());
                    }
                }
                let r_last = (seq_len - 1) as usize;
                println!(
                    "text_h: nans={nans} max_abs={mx:.4} row0[0]={:.4} row4[0]={:.4} row_last[0]={:.4}",
                    hp[0],
                    hp[4 * TEXT_DIM],
                    hp[r_last * TEXT_DIM]
                );
            }
            checks.check(
                ok_mm != 0 && seq_len > 1024 && !tags.is_null(),
                "multimodal prompt encodes vision tokens, DeepStack and MRoPE",
            );

            let out_lh = 64usize;
            let out_lw = 64usize;
            let out_h = out_lh * VAE_STRIDE;
            let out_w = out_lw * VAE_STRIDE;
            let mut out_lat = vec![0.0f32; VAE_CHANNELS * out_lh * out_lw];
            let mut out_rgb = vec![0u8; out_h * out_w * RGB_CHANNELS];
            let t_dit = monotonic_seconds();
            let ok_dit = minimax_h3_dit_sample(
                dit,
                &raw const text_h,
                seq_len,
                tags,
                &raw const dit_ref,
                1,
                out_lh as c_int,
                out_lw as c_int,
                42,
                out_lat.as_mut_ptr(),
                ptr::null(),
            );
            println!(
                "DiT edit 1024x1024 (6 steps, seq={seq_len} + 2048 vis): {:.2} s",
                monotonic_seconds() - t_dit
            );
            let ok_dec = ok_dit != 0
                && minimax_h3_image_vae_decode(
                    vae,
                    out_lat.as_ptr(),
                    out_lh as c_int,
                    out_lw as c_int,
                    out_rgb.as_mut_ptr(),
                    ptr::null(),
                ) != 0;
            let ref_1024 = if ref_w == out_w as c_int && ref_h == out_h as c_int {
                ref_rgb
            } else {
                image_resize_rgb_lanczos(ref_rgb, ref_w, ref_h, out_w as c_int, out_h as c_int)
            };
            let corr_keep = if ok_dec {
                let ref_slice = core::slice::from_raw_parts(ref_1024, out_w * out_h * RGB_CHANNELS);
                rgb_corr(ref_slice, &out_rgb)
            } else {
                0.0
            };
            println!("preserve-reference edit correlation with reference1: {corr_keep:.4}");
            checks.check(
                ok_dec && corr_keep > 0.70,
                "preserve-reference edit closely reproduces reference image (corr > 0.70)",
            );

            if let Some(path) = &out_path
                && ok_dec
            {
                let mut png_len: usize = 0;
                let mut perr: *const c_char = ptr::null();
                let png = image_encode_png(
                    out_rgb.as_ptr(),
                    out_w as c_int,
                    out_h as c_int,
                    &raw mut png_len,
                    &raw mut perr,
                );
                if !png.is_null() {
                    fs::write(path, core::slice::from_raw_parts(png, png_len))
                        .expect("write edited PNG");
                    println!("wrote {path} ({png_len} bytes)");
                    libc::free(png.cast::<c_void>());
                }
            }
            gpu_free(&raw mut text_h);
            libc::free(tags.cast::<c_void>());

            let ref_slice = core::slice::from_raw_parts(
                ref_rgb,
                (ref_w as usize) * (ref_h as usize) * RGB_CHANNELS,
            );
            let ref_m = mean_rgb(ref_slice);
            println!(
                "reference1 ({ref_w}x{ref_h}) mean RGB=({:.1}, {:.1}, {:.1})",
                ref_m[0], ref_m[1], ref_m[2]
            );

            // 2. Instruction-following check at 512x512: red vs blue lighting edit.
            let h512 = 32usize;
            let w512 = 32usize;
            let mut lat512_r = vec![0.0f32; VAE_CHANNELS * h512 * w512];
            let mut lat512_b = vec![0.0f32; VAE_CHANNELS * h512 * w512];
            let mut rgb512 = vec![0u8; (h512 * VAE_STRIDE) * (w512 * VAE_STRIDE) * RGB_CHANNELS];

            let mut rh = Buf::default();
            let mut bh = Buf::default();
            let mut rlen: c_int = 0;
            let mut blen: c_int = 0;
            let mut rtags: *mut c_int = ptr::null_mut();
            let mut btags: *mut c_int = ptr::null_mut();

            let ok_r = minimax_h3_encode_multimodal_prompt(
                te,
                vis,
                c"Apply an intense crimson red color filter and bright red lighting over the entire scene of <Picture 1>."
                    .as_ptr(),
                &raw const vis_ref,
                1,
                shared,
                &raw mut rh,
                &raw mut rlen,
                &raw mut rtags,
                ptr::null(),
            ) != 0
                && minimax_h3_dit_sample(
                    dit,
                    &raw const rh,
                    rlen,
                    rtags,
                    &raw const dit_ref,
                    1,
                    h512 as c_int,
                    w512 as c_int,
                    9,
                    lat512_r.as_mut_ptr(),
                    ptr::null(),
                ) != 0
                && minimax_h3_image_vae_decode(
                    vae,
                    lat512_r.as_ptr(),
                    h512 as c_int,
                    w512 as c_int,
                    rgb512.as_mut_ptr(),
                    ptr::null(),
                ) != 0;
            let red_m = if ok_r { mean_rgb(&rgb512) } else { [0.0; 3] };

            let ok_b = minimax_h3_encode_multimodal_prompt(
                te,
                vis,
                c"Apply an intense deep sapphire blue color filter and bright blue lighting over the entire scene of <Picture 1>."
                    .as_ptr(),
                &raw const vis_ref,
                1,
                shared,
                &raw mut bh,
                &raw mut blen,
                &raw mut btags,
                ptr::null(),
            ) != 0
                && minimax_h3_dit_sample(
                    dit,
                    &raw const bh,
                    blen,
                    btags,
                    &raw const dit_ref,
                    1,
                    h512 as c_int,
                    w512 as c_int,
                    9,
                    lat512_b.as_mut_ptr(),
                    ptr::null(),
                ) != 0
                && minimax_h3_image_vae_decode(
                    vae,
                    lat512_b.as_ptr(),
                    h512 as c_int,
                    w512 as c_int,
                    rgb512.as_mut_ptr(),
                    ptr::null(),
                ) != 0;
            let blue_m = if ok_b { mean_rgb(&rgb512) } else { [0.0; 3] };

            let mut h_last_diff = 0.0f32;
            let mut lat_diff = 0.0f32;
            if ok_r && ok_b && rlen > 0 && blen > 0 {
                let rp = core::slice::from_raw_parts(
                    rh.ptr.cast::<f32>().add(((rlen - 1) as usize) * TEXT_DIM),
                    TEXT_DIM,
                );
                let bp = core::slice::from_raw_parts(
                    bh.ptr.cast::<f32>().add(((blen - 1) as usize) * TEXT_DIM),
                    TEXT_DIM,
                );
                h_last_diff = rp
                    .iter()
                    .zip(bp)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                lat_diff = lat512_r
                    .iter()
                    .zip(&lat512_b)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
            }
            println!(
                "rlen={rlen} blen={blen} h_last_max_diff={h_last_diff:.4} lat_max_diff={lat_diff:.4}"
            );
            println!(
                "red-lit edit mean RGB=({:.1}, {:.1}, {:.1}), blue-lit edit mean RGB=({:.1}, {:.1}, {:.1})",
                red_m[0], red_m[1], red_m[2], blue_m[0], blue_m[1], blue_m[2]
            );
            checks.check(
                ok_r && ok_b && (red_m[0] - red_m[2]) > (blue_m[0] - blue_m[2]) + 40.0,
                "reference image edit shifts scene color according to red vs blue prompt",
            );

            gpu_free(&raw mut bh);
            gpu_free(&raw mut rh);
            libc::free(btags.cast::<c_void>());
            libc::free(rtags.cast::<c_void>());
            if ref_1024 != ref_rgb {
                libc::free(ref_1024.cast::<c_void>());
            }
            if vae_rgb != ref_rgb {
                libc::free(vae_rgb.cast::<c_void>());
            }
            libc::free(ref_rgb.cast::<c_void>());
            minimax_h3_image_vae_close(vae);
            minimax_h3_dit_close(dit);
            minimax_h3_vision_encoder_close(vis);
            minimax_h3_text_encoder_close(te);
        }
        checks.finish();
    });
}
