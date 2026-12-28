//! Metal GPU integration tests for MiniMax-H3 image, audio, and video VAE kernels.

use core::ffi::{CStr, c_int, c_void};
use core::ptr;
use eremite_core::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_alloc, gpu_copy_bytes, gpu_find_kernel, gpu_free, gpu_new,
    gpu_return_freed_memory,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{MemorySlot, memory_free, memory_new, memory_shared};

/// Sign bit mask inside an IEEE-754 binary16 word.
const F16_SIGN_MASK: u32 = 0x8000;
/// Bit shift moving an `f32` sign bit into the `f16` sign position.
const F32_TO_F16_SIGN_SHIFT: u32 = 16;
/// Exponent field bit shift inside `f32`.
const F32_EXP_SHIFT: u32 = 23;
/// Unshifted exponent field mask inside `f32`.
const F32_EXP_MASK: u32 = 0xFF;
/// Fraction field mask inside `f32`.
const F32_FRAC_MASK: u32 = 0x7F_FFFF;
/// Implicit leading significand bit inside `f32`.
const F32_IMPLICIT_BIT: u32 = 1 << 23;
/// Exponent field bit shift inside `f16`.
const F16_EXP_SHIFT: u32 = 10;
/// Unshifted exponent mask for infinity/NaN inside `f16`.
const F16_EXP_INF: u32 = 0x1F;
/// Unshifted fraction mask inside `f16`.
const F16_FRAC_MASK: u32 = 0x03FF;
/// Implicit leading significand bit inside `f16`.
const F16_IMPLICIT_BIT: u32 = 0x0400;
/// Quiet NaN payload bit inside `f16`.
const F16_QNAN_BIT: u32 = 0x0200;
/// Fraction bit-width difference between `f32` and `f16`.
const F16_FRAC_SHIFT: u32 = 13;
/// Exponent bias difference (`127 - 15`) between `f32` and `f16`.
const F16_BIAS_DIFF: i32 = 112;
/// Smallest unbiased shifted exponent that can round to a non-zero `f16` subnormal.
const F16_MIN_SUBNORMAL_EXP: i32 = -10;
/// Right-shift applied to the implicit `f32` mantissa when `h_exp == 0`.
const F16_SUBNORMAL_BASE_SHIFT: i32 = 14;
/// Half-ULP rounding bias for normal `f32` to `f16` ties-to-even rounding.
const F16_ROUND_BIAS: u32 = 0x0FFF;
/// Starting biased `f32` exponent when normalizing an `f16` subnormal (`127 - 14`).
const F16_SUBNORMAL_EXP: u32 = 113;
/// `f32` infinity exponent bits.
const F32_INF_BITS: u32 = 0x7F80_0000;
/// `f32` quiet NaN exponent and payload bits.
const F32_QNAN_BITS: u32 = 0x7FC0_0000;

/// Linear congruential generator multiplier matching audio and video VAE C tests.
const LCG_MUL: u32 = 1_664_525;
/// Linear congruential generator increment matching audio and video VAE C tests.
const LCG_ADD: u32 = 1_013_904_223;
/// Right shift extracting the upper 24 bits from the LCG state.
const LCG_SHIFT: u32 = 8;
/// Mask selecting 24 pseudorandom bits from the LCG state.
const LCG_MASK: u32 = 0x00FF_FFFF;
/// Normalization factor `2^-24` for LCG uniform sampling.
const LCG_SCALE: f32 = 1.0 / (1_u32 << 24) as f32;

/// Owned Metal GPU buffer released automatically when dropped.
struct OwnedBuf {
    /// Underlying Metal buffer descriptor.
    raw: Buf,
}

impl OwnedBuf {
    /// Allocates `bytes` on `gpu` billed to `slot`.
    fn alloc(gpu: *mut Gpu, slot: *mut MemorySlot, bytes: usize) -> Self {
        // SAFETY: `gpu` and `slot` remain live until after every `OwnedBuf` drops.
        let raw = unsafe { gpu_alloc(gpu, slot, bytes) };
        Self { raw }
    }

    /// Returns a pointer to the raw `Buf` descriptor.
    fn as_ptr(&self) -> *const Buf {
        &raw const self.raw
    }

    /// Zero-fills the mapped allocation.
    fn zero(&mut self) {
        // SAFETY: Exclusive borrow of mapped unified-memory allocation.
        unsafe { ptr::write_bytes(self.raw.ptr, 0, self.raw.size) };
    }

    /// Returns a shared typed slice of `len` items at byte offset 0.
    fn as_slice<T>(&self, len: usize) -> &[T] {
        assert!(len * core::mem::size_of::<T>() <= self.raw.size);
        // SAFETY: Unified Metal buffer is page-aligned and sized for `len` items of `T`.
        unsafe { core::slice::from_raw_parts(self.raw.ptr.cast::<T>(), len) }
    }

    /// Returns a mutable typed slice of `len` items at byte offset 0.
    fn as_mut_slice<T>(&mut self, len: usize) -> &mut [T] {
        assert!(len * core::mem::size_of::<T>() <= self.raw.size);
        // SAFETY: Exclusive borrow of page-aligned unified memory sized for `len` items of `T`.
        unsafe { core::slice::from_raw_parts_mut(self.raw.ptr.cast::<T>(), len) }
    }
}

impl Drop for OwnedBuf {
    /// Releases the Metal GPU buffer once while its `MemorySlot` is live.
    fn drop(&mut self) {
        if self.raw.is_valid() {
            // SAFETY: Releases the allocation once while its `MemorySlot` is still live.
            unsafe { gpu_free(&raw mut self.raw) };
        }
    }
}

/// Compiles the embedded Metal shader library and returns a new GPU handle.
fn open_gpu() -> *mut Gpu {
    // SAFETY: `kernel_library_source` returns the static embedded shader source and byte length.
    unsafe {
        let mut src_len = 0usize;
        let src = kernel_library_source(&raw mut src_len);
        gpu_new(src, src_len)
    }
}

/// Looks up a compiled Metal kernel by NUL-terminated name.
fn find_kernel(gpu: *mut Gpu, name: &CStr) -> c_int {
    // SAFETY: `gpu` is live and `name` is NUL-terminated.
    unsafe { gpu_find_kernel(gpu, name.as_ptr()) }
}

/// Copies a typed `#[repr(C)]` parameter value inline to argument index `idx`.
fn copy_param<T>(cmd: *mut GpuCommandBuffer, idx: c_int, param: &T) {
    // SAFETY: Caller provides an active command buffer and initialized `param`.
    unsafe {
        gpu_copy_bytes(
            cmd,
            idx,
            ptr::from_ref(param).cast::<c_void>(),
            core::mem::size_of_val(param),
        );
    }
}

/// Records and prints a single check outcome.
fn record_check(failures: &mut usize, ok: bool, what: &str) {
    println!("{}: {what}", if ok { "ok" } else { "FAIL" });
    if !ok {
        *failures += 1;
    }
}

/// Returns a deterministic pseudo-random float in `[-1, 1)` using the 32-bit LCG.
fn lcg_float(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(LCG_MUL).wrapping_add(LCG_ADD);
    let v = (*state >> LCG_SHIFT) & LCG_MASK;
    2.0 * v as f32 * LCG_SCALE - 1.0
}

/// Reflects coordinate `c` into `0..limit` matching PyTorch reflect padding.
fn reflect_coord(mut c: isize, limit: usize) -> usize {
    if limit <= 1 {
        return 0;
    }
    let lim = limit as isize;
    if c < 0 {
        c = -c;
    }
    if c >= lim {
        c = 2 * lim - 2 - c;
    }
    c.clamp(0, lim - 1) as usize
}

/// Converts an IEEE-754 `f32` to a binary16 bit pattern using round-to-nearest ties-to-even.
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> F32_TO_F16_SIGN_SHIFT) & F16_SIGN_MASK;
    let exp = (bits >> F32_EXP_SHIFT) & F32_EXP_MASK;
    let frac = bits & F32_FRAC_MASK;
    if exp == F32_EXP_MASK {
        if frac == 0 {
            return (sign | (F16_EXP_INF << F16_EXP_SHIFT)) as u16;
        }
        return (sign | (F16_EXP_INF << F16_EXP_SHIFT) | F16_QNAN_BIT | (frac >> F16_FRAC_SHIFT))
            as u16;
    }
    let h_exp = exp as i32 - F16_BIAS_DIFF;
    if h_exp <= 0 {
        if h_exp < F16_MIN_SUBNORMAL_EXP {
            return sign as u16;
        }
        let shift = (F16_SUBNORMAL_BASE_SHIFT - h_exp) as u32;
        let mant = F32_IMPLICIT_BIT | frac;
        let half = 1_u32 << (shift - 1);
        let mask = (1_u32 << shift) - 1;
        let mut q = mant >> shift;
        let rem = mant & mask;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return (sign | q) as u16;
    }
    if h_exp >= F16_EXP_INF as i32 {
        return (sign | (F16_EXP_INF << F16_EXP_SHIFT)) as u16;
    }
    let rounded_frac = (frac + F16_ROUND_BIAS + ((frac >> F16_FRAC_SHIFT) & 1)) >> F16_FRAC_SHIFT;
    let combined = ((h_exp as u32) << F16_EXP_SHIFT) + rounded_frac;
    (sign | combined) as u16
}

/// Converts an IEEE-754 binary16 bit pattern to `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let raw = u32::from(bits);
    let sign = (raw & F16_SIGN_MASK) << 16;
    let exp = (raw >> F16_EXP_SHIFT) & F16_EXP_INF;
    let frac = raw & F16_FRAC_MASK;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut mantissa = frac;
        let mut shift_exp = F16_SUBNORMAL_EXP;
        while (mantissa & F16_IMPLICIT_BIT) == 0 {
            mantissa <<= 1;
            shift_exp -= 1;
        }
        mantissa &= F16_FRAC_MASK;
        return f32::from_bits(sign | (shift_exp << F32_EXP_SHIFT) | (mantissa << F16_FRAC_SHIFT));
    }
    if exp == F16_EXP_INF {
        if frac == 0 {
            return f32::from_bits(sign | F32_INF_BITS);
        }
        return f32::from_bits(sign | F32_QNAN_BITS | (frac << F16_FRAC_SHIFT));
    }
    f32::from_bits(
        sign | ((exp + F16_BIAS_DIFF as u32) << F32_EXP_SHIFT) | (frac << F16_FRAC_SHIFT),
    )
}

/// Image VAE spatial tiling and 2D ViT/CNN checks ported from `tests/gpu/minimax_h3_vae.c`.
mod image_vae_test {
    use super::{
        OwnedBuf, copy_param, f16_to_f32, f32_to_f16, find_kernel, record_check, reflect_coord,
    };
    use eremite_core::gpu::{
        Gpu, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_run_kernel, gpu_select_kernel, gpu_sync,
    };
    use eremite_core::memory::MemorySlot;
    use eremite_core::model::minimax_h3::image_vae::minimax_h3_image_vae_split_tiles;

    /// Latent channel count matching `minimax_h3_vae.metal`.
    const LATENT_CH: usize = 24;
    /// Hidden dimension of the 2D ViT decoder.
    const VAE_DIM: usize = 1024;
    /// Attention head count of the 2D ViT decoder.
    const HEADS: usize = 16;
    /// Dimension per attention head.
    const HEAD_DIM: usize = 64;
    /// Total 2D rotary pairs per head.
    const ROT_PAIRS: usize = 16;
    /// Rotary frequencies per spatial axis.
    const FREQ_PER_AXIS: usize = 8;
    /// Number of learned register suffix tokens.
    const REGISTERS: usize = 4;
    /// Total suffix tokens (4 registers plus 1 zero token).
    const SUFFIX: usize = REGISTERS + 1;
    /// Each attention group produces 32 queries and reads 64-key tiles.
    const ATTN_GROUP_ROWS: u32 = 32;
    /// Two lanes reduce each query row.
    const ATTN_THREADS: u32 = 2 * ATTN_GROUP_ROWS;
    /// Row tile height for FP16 matrices and attention padding.
    const TILE_M: usize = 64;
    /// Column tile width for FP16 matrix kernels.
    const TILE_N: usize = 64;
    /// Threads per threadgroup for FP16 matrix kernels.
    const MM_THREADS: u32 = 128;
    /// Threads per threadgroup for LayerNorm and GroupNorm kernels.
    const NORM_THREADS: u32 = 256;
    /// Threads per threadgroup for tile embedding kernels.
    const EMBED_THREADS: u32 = 256;
    /// Threads per threadgroup for QKV head splitting and RoPE.
    const HEADS_THREADS: u32 = 32;
    /// Threads per threadgroup for packing, im2col, and elementwise kernels.
    const ELEM_THREADS: u32 = 32;
    /// LayerNorm and QK-Norm variance epsilon.
    const NORM_EPS: f32 = 1e-5;
    /// Full circle angle `2 * pi` in radians.
    const TWO_PI: f32 = core::f32::consts::TAU;
    /// Maximum absolute error allowed for FP32 VAE kernels.
    const FP32_TOL: f32 = 1e-4;
    /// Maximum absolute error allowed for FP16 VAE kernels.
    const FP16_TOL: f32 = 2e-2;

    /// Parameters passed to `minimax_h3_x_f16`.
    #[repr(C)]
    #[allow(dead_code)]
    struct F16XParam {
        /// Active row count.
        m: u32,
        /// Inner width in elements.
        k: u32,
        /// Input row stride in elements.
        lda: u32,
    }

    /// Parameters passed to `minimax_h3_mm_f16`.
    #[repr(C)]
    #[allow(dead_code)]
    struct F16MMParam {
        /// Active row count.
        m: u32,
        /// Output width in columns.
        n: u32,
        /// Inner width in elements.
        k: u32,
        /// Output row stride in elements.
        ldy: u32,
        /// Non-zero when bias is added.
        has_bias: u32,
    }

    /// Parameters passed to `minimax_h3_add_scaled`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AddScaledParam {
        /// Row count.
        rows: u32,
        /// Row width in floats.
        dim: u32,
    }

    /// Parameters passed to `minimax_h3_swiglu_chunked`.
    #[repr(C)]
    #[allow(dead_code)]
    struct SwigluChunkedParam {
        /// Row count.
        rows: u32,
        /// Half-width inner dimension.
        inner: u32,
    }

    /// Parameters passed to `minimax_h3_layernorm`.
    #[repr(C)]
    #[allow(dead_code)]
    struct LayerNormParam {
        /// Row width in floats.
        n: u32,
        /// Normalization epsilon.
        eps: f32,
    }

    /// Parameters passed to `minimax_h3_vae_embed`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VaeEmbedParam {
        /// Latent tile height.
        h_lat: u32,
        /// Latent tile width.
        w_lat: u32,
    }

    /// Parameters passed to `minimax_h3_vae_heads`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VaeHeadsParam {
        /// Active sequence length.
        rows: u32,
        /// Padded sequence head stride.
        padded: u32,
        /// Latent tile height.
        h_lat: u32,
        /// Latent tile width.
        w_lat: u32,
        /// Non-affine QK RMSNorm epsilon.
        eps: f32,
    }

    /// Parameters passed to `minimax_h3_vae_attend`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VaeAttendParam {
        /// Active sequence length.
        rows: u32,
        /// Padded sequence head stride.
        padded: u32,
    }

    /// Parameters passed to `minimax_h3_groupnorm_silu`.
    #[repr(C)]
    #[allow(dead_code)]
    struct GroupNormParam {
        /// Spatial pixel count (`H * W`).
        hw: u32,
        /// Channel count.
        channels: u32,
        /// Group count.
        groups: u32,
        /// Normalization epsilon.
        eps: f32,
    }

    /// Parameters passed to `minimax_h3_im2col_f16`.
    #[repr(C)]
    #[allow(dead_code)]
    struct Im2ColParam {
        /// Input spatial height.
        in_h: u32,
        /// Input spatial width.
        in_w: u32,
        /// Input channel count.
        cin: u32,
        /// Output spatial width.
        out_w: u32,
        /// Starting output row.
        out_y0: u32,
        /// Output strip height.
        strip_h: u32,
        /// Convolution kernel side length.
        ksize: u32,
        /// Spatial stride.
        stride: u32,
        /// Top reflect padding.
        pad_t: u32,
        /// Left reflect padding.
        pad_l: u32,
        /// Padded inner `K` width rounded to 64.
        k_padded: u32,
    }

    /// Configuration for one 2D encoder convolution test case.
    struct ConvCase {
        /// Input height.
        in_h: usize,
        /// Input width.
        in_w: usize,
        /// Input channels.
        cin: usize,
        /// Output channels.
        cout: usize,
        /// Square kernel side.
        ksize: usize,
        /// Spatial stride.
        stride: usize,
        /// Symmetric top/left padding.
        pad: usize,
        /// Human-readable assertion label.
        label: &'static str,
    }

    /// Advances the 32-bit xorshift state and returns the next word.
    fn rng_next(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        x
    }

    /// Returns a deterministic float in `[-1, 1)` from xorshift32.
    fn rng_float(state: &mut u32) -> f32 {
        (rng_next(state) & 0x00FF_FFFF) as f32 / 0x0080_0000_u32 as f32 - 1.0
    }

    /// Tests `minimax_h3_image_vae_split_tiles` invariants across single- and multi-tile sizes.
    fn test_split_tiles(failures: &mut usize) {
        let p256 = minimax_h3_image_vae_split_tiles(256);
        record_check(
            failures,
            p256.count == 1 && p256.start[0] == 0 && p256.len[0] == 256,
            "256 px fits in one tile with no overlap",
        );

        let p1024 = minimax_h3_image_vae_split_tiles(1024);
        let mut ok1024 =
            p1024.count == 5 && p1024.start[0] == 0 && p1024.start[4] + p1024.len[4] == 1024;
        for &ov in &p1024.overlap[..4] {
            ok1024 &= ov == 64;
        }
        record_check(
            failures,
            ok1024,
            "1024 px splits into five 256 px tiles with 64 px overlaps",
        );

        let sizes = [128, 320, 512, 768, 1088, 1440, 2048];
        let mut all_ok = true;
        for len in sizes {
            let p = minimax_h3_image_vae_split_tiles(len);
            let cnt = p.count as usize;
            all_ok &= p.count >= 1 && p.start[0] == 0 && p.start[cnt - 1] + p.len[cnt - 1] == len;
            for i in 0..cnt {
                all_ok &= p.start[i] % 16 == 0 && p.len[i] % 16 == 0;
            }
            for i in 0..cnt.saturating_sub(1) {
                all_ok &= p.overlap[i] >= 64 && p.overlap[i] % 16 == 0;
                all_ok &= p.start[i] + p.len[i] - p.overlap[i] == p.start[i + 1];
            }
        }
        record_check(
            failures,
            all_ok,
            "spatial tile plans cover every axis cleanly with 16 px alignment",
        );
    }

    /// Compares every half word, including the padding after a partial tile.
    fn test_decoder_inputs(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let rows = TILE_M + 1;
        let padded = rows.next_multiple_of(TILE_M);
        let mut rng = 42;
        let convert = find_kernel(gpu, c"minimax_h3_x_f16");
        for gated in [false, true] {
            let dim = if gated { 4 * VAE_DIM } else { VAE_DIM };
            let stride = if gated { dim * 2 } else { dim };
            let (original, fused) = if gated {
                (c"minimax_h3_swiglu_chunked", c"minimax_h3_vae_swiglu")
            } else {
                (c"minimax_h3_rmsnorm", c"minimax_h3_vae_norm")
            };
            let original = find_kernel(gpu, original);
            let fused = find_kernel(gpu, fused);
            let mut input = OwnedBuf::alloc(gpu, slot, rows * stride * size_of::<f32>());
            let mut weight = OwnedBuf::alloc(gpu, slot, dim * size_of::<f32>());
            let scratch = OwnedBuf::alloc(gpu, slot, rows * dim * size_of::<f32>());
            let words = padded * dim;
            let expected = OwnedBuf::alloc(gpu, slot, words * size_of::<u16>());
            let mut actual = OwnedBuf::alloc(gpu, slot, words * size_of::<u16>());
            actual.as_mut_slice::<u16>(words).fill(u16::MAX);
            for value in input.as_mut_slice::<f32>(rows * stride) {
                *value = rng_float(&mut rng);
            }
            for value in weight.as_mut_slice::<f32>(dim) {
                *value = rng_float(&mut rng);
            }
            let width = dim as u32;
            let count = rows as u32;
            let padded = padded as u32;
            let vectors = (width / 4).div_ceil(ELEM_THREADS);
            // SAFETY: Both paths read the same live rows. Half buffers include every padding row.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                let cmd = &raw mut cmd;
                gpu_select_kernel(cmd, original);
                gpu_bind_buffer(cmd, 0, input.as_ptr(), 0);
                if gated {
                    gpu_bind_buffer(cmd, 1, scratch.as_ptr(), 0);
                    copy_param(cmd, 2, &[count, width]);
                    gpu_run_kernel(
                        cmd,
                        width.div_ceil(ELEM_THREADS),
                        count,
                        1,
                        ELEM_THREADS,
                        1,
                        1,
                    );
                } else {
                    gpu_bind_buffer(cmd, 1, weight.as_ptr(), 0);
                    gpu_bind_buffer(cmd, 2, scratch.as_ptr(), 0);
                    copy_param(cmd, 3, &[width, NORM_EPS.to_bits()]);
                    gpu_run_kernel(cmd, count, 1, 1, NORM_THREADS, 1, 1);
                }
                gpu_select_kernel(cmd, convert);
                gpu_bind_buffer(cmd, 0, scratch.as_ptr(), 0);
                gpu_bind_buffer(cmd, 1, expected.as_ptr(), 0);
                copy_param(cmd, 2, &[count, width, width]);
                gpu_run_kernel(cmd, vectors, padded, 1, ELEM_THREADS, 1, 1);
                gpu_select_kernel(cmd, fused);
                gpu_bind_buffer(cmd, 0, input.as_ptr(), 0);
                if gated {
                    gpu_bind_buffer(cmd, 1, actual.as_ptr(), 0);
                    copy_param(cmd, 2, &[count, width, stride as u32]);
                    gpu_run_kernel(cmd, vectors, padded, 1, ELEM_THREADS, 1, 1);
                } else {
                    gpu_bind_buffer(cmd, 1, weight.as_ptr(), 0);
                    gpu_bind_buffer(cmd, 2, actual.as_ptr(), 0);
                    copy_param(cmd, 3, &[count, width, NORM_EPS.to_bits()]);
                    gpu_run_kernel(cmd, padded, 1, 1, NORM_THREADS, 1, 1);
                }
                gpu_commit(cmd);
                gpu_sync(gpu);
            }
            record_check(
                failures,
                actual.as_slice::<u16>(words) == expected.as_slice::<u16>(words),
                if gated {
                    "decoder SwiGLU matches FP32 then FP16"
                } else {
                    "decoder RMSNorm matches FP32 then FP16"
                },
            );
        }
    }

    /// Tests native FP16 matmul with and without bias.
    fn test_f16_matmul(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_xf16 = find_kernel(gpu, c"minimax_h3_x_f16");
        let k_mm = find_kernel(gpu, c"minimax_h3_mm_f16");
        let ms = [1usize, 16, 17, TILE_M, 65, 261];
        let k = 128usize;
        let n = 192usize;
        let mut rng = 0x1122_3344_u32;

        let mut w = OwnedBuf::alloc(gpu, slot, n * k * 2);
        let mut bias = OwnedBuf::alloc(gpu, slot, n * 4);
        for wv in w.as_mut_slice::<u16>(n * k) {
            *wv = f32_to_f16(rng_float(&mut rng) * 0.5);
        }
        for bv in bias.as_mut_slice::<f32>(n) {
            *bv = rng_float(&mut rng);
        }
        let wh = w.as_slice::<u16>(n * k);
        let bf = bias.as_slice::<f32>(n);

        let mut ok_plain = true;
        let mut ok_bias = true;
        for m in ms {
            let padded = m.div_ceil(TILE_M) * TILE_M;
            let mut x = OwnedBuf::alloc(gpu, slot, m * k * 4);
            let xh = OwnedBuf::alloc(gpu, slot, padded * k * 2);
            let y = OwnedBuf::alloc(gpu, slot, m * n * 4);
            for xv in x.as_mut_slice::<f32>(m * k) {
                *xv = rng_float(&mut rng);
            }
            let xf = x.as_slice::<f32>(m * k);

            for has_bias in [false, true] {
                let xp = F16XParam {
                    m: m as u32,
                    k: k as u32,
                    lda: k as u32,
                };
                let mp = F16MMParam {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    ldy: n as u32,
                    has_bias: u32::from(has_bias),
                };
                // SAFETY: Bound buffers cover padded FP16 matrix tiles through `gpu_sync`.
                unsafe {
                    let mut cmd = gpu_begin(gpu);
                    gpu_select_kernel(&raw mut cmd, k_xf16);
                    gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 1, xh.as_ptr(), 0);
                    copy_param(&raw mut cmd, 2, &xp);
                    gpu_run_kernel(
                        &raw mut cmd,
                        ((k / 4) as u32).div_ceil(ELEM_THREADS),
                        padded as u32,
                        1,
                        ELEM_THREADS,
                        1,
                        1,
                    );

                    gpu_select_kernel(&raw mut cmd, k_mm);
                    gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 1, xh.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 2, bias.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 3, y.as_ptr(), 0);
                    copy_param(&raw mut cmd, 4, &mp);
                    gpu_run_kernel(
                        &raw mut cmd,
                        n.div_ceil(TILE_N) as u32,
                        (padded / TILE_M) as u32,
                        1,
                        MM_THREADS,
                        1,
                        1,
                    );
                    gpu_commit(&raw mut cmd);
                    gpu_sync(gpu);
                }

                let yf = y.as_slice::<f32>(m * n);
                for r in 0..m {
                    let xr = &xf[r * k..(r + 1) * k];
                    for c in 0..n {
                        let wc = &wh[c * k..(c + 1) * k];
                        let mut sum = 0.0_f32;
                        for (&xv, &wv) in xr.iter().zip(wc.iter()) {
                            sum += f16_to_f32(f32_to_f16(xv)) * f16_to_f32(wv);
                        }
                        let ref_val = sum + if has_bias { bf[c] } else { 0.0 };
                        let got = yf[r * n + c];
                        if !got.is_finite() || (got - ref_val).abs() > FP16_TOL {
                            if has_bias {
                                ok_bias = false;
                            } else {
                                ok_plain = false;
                            }
                        }
                    }
                }
            }
        }
        record_check(
            failures,
            ok_plain,
            "native FP16 matmul without bias matches CPU reference",
        );
        record_check(
            failures,
            ok_bias,
            "native FP16 matmul with bias matches CPU reference",
        );
    }

    /// Tests LayerNorm, chunked SwiGLU, scaled residual add, and 2D VAE tile embedding.
    fn test_norms_and_embed(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_ln = find_kernel(gpu, c"minimax_h3_layernorm");
        let k_sw = find_kernel(gpu, c"minimax_h3_swiglu_chunked");
        let k_sc = find_kernel(gpu, c"minimax_h3_add_scaled");
        let k_emb = find_kernel(gpu, c"minimax_h3_vae_embed");
        let mut rng = 0x5566_7788_u32;

        {
            let rows = 5usize;
            let inner = 128usize;
            let dim = 2 * inner;
            let mut x = OwnedBuf::alloc(gpu, slot, rows * dim * 4);
            let mut w = OwnedBuf::alloc(gpu, slot, dim * 4);
            let mut b = OwnedBuf::alloc(gpu, slot, dim * 4);
            let ln = OwnedBuf::alloc(gpu, slot, rows * dim * 4);
            let sw = OwnedBuf::alloc(gpu, slot, rows * inner * 4);
            let mut scale = OwnedBuf::alloc(gpu, slot, dim * 4);
            for v in x.as_mut_slice::<f32>(rows * dim) {
                *v = rng_float(&mut rng) * 2.0;
            }
            for i in 0..dim {
                w.as_mut_slice::<f32>(dim)[i] = 0.5 + rng_float(&mut rng);
                b.as_mut_slice::<f32>(dim)[i] = rng_float(&mut rng) * 0.25;
                scale.as_mut_slice::<f32>(dim)[i] = rng_float(&mut rng);
            }
            let x_copy = x.as_slice::<f32>(rows * dim).to_vec();

            let lnp = LayerNormParam {
                n: dim as u32,
                eps: NORM_EPS,
            };
            let swp = SwigluChunkedParam {
                rows: rows as u32,
                inner: inner as u32,
            };
            let scp = AddScaledParam {
                rows: rows as u32,
                dim: dim as u32,
            };
            // SAFETY: Bound buffers cover `rows * dim` and `rows * inner` through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_ln);
                gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, b.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, ln.as_ptr(), 0);
                copy_param(&raw mut cmd, 4, &lnp);
                gpu_run_kernel(&raw mut cmd, rows as u32, 1, 1, NORM_THREADS, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_sw);
                gpu_bind_buffer(&raw mut cmd, 0, ln.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, sw.as_ptr(), 0);
                copy_param(&raw mut cmd, 2, &swp);
                gpu_run_kernel(
                    &raw mut cmd,
                    (inner as u32).div_ceil(ELEM_THREADS),
                    rows as u32,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );

                gpu_select_kernel(&raw mut cmd, k_sc);
                gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, ln.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, scale.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &scp);
                gpu_run_kernel(
                    &raw mut cmd,
                    (dim as u32).div_ceil(ELEM_THREADS),
                    rows as u32,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            let wf = w.as_slice::<f32>(dim);
            let bf = b.as_slice::<f32>(dim);
            let lnf = ln.as_slice::<f32>(rows * dim);
            let swf = sw.as_slice::<f32>(rows * inner);
            let scf = scale.as_slice::<f32>(dim);
            let xf = x.as_slice::<f32>(rows * dim);
            let mut ln_ok = true;
            let mut sw_ok = true;
            let mut sc_ok = true;
            for r in 0..rows {
                let xr = &x_copy[r * dim..(r + 1) * dim];
                let mean = xr.iter().copied().sum::<f32>() / dim as f32;
                let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>();
                let inv = 1.0 / (var / dim as f32 + NORM_EPS).sqrt();
                for c in 0..dim {
                    let ref_ln = wf[c] * ((xr[c] - mean) * inv) + bf[c];
                    if (lnf[r * dim + c] - ref_ln).abs() > FP32_TOL {
                        ln_ok = false;
                    }
                    let ref_sc = xr[c] + scf[c] * ref_ln;
                    if (xf[r * dim + c] - ref_sc).abs() > FP32_TOL {
                        sc_ok = false;
                    }
                }
                for c in 0..inner {
                    let g = lnf[r * dim + c];
                    let u = lnf[r * dim + inner + c];
                    let ref_sw = g / (1.0 + (-g).exp()) * u;
                    if (swf[r * inner + c] - ref_sw).abs() > FP32_TOL {
                        sw_ok = false;
                    }
                }
            }
            record_check(failures, ln_ok, "VAE LayerNorm matches CPU reference");
            record_check(failures, sw_ok, "VAE chunked SwiGLU matches CPU reference");
            record_check(
                failures,
                sc_ok,
                "VAE channel-scaled residual add matches CPU reference",
            );
        }

        {
            let h_lat = 3usize;
            let w_lat = 4usize;
            let patches = h_lat * w_lat;
            let seq = patches + SUFFIX;
            let mut z = OwnedBuf::alloc(gpu, slot, LATENT_CH * patches * 4);
            let mut pqc_w = OwnedBuf::alloc(gpu, slot, LATENT_CH * LATENT_CH * 4);
            let mut pqc_b = OwnedBuf::alloc(gpu, slot, LATENT_CH * 4);
            let mut emb_w = OwnedBuf::alloc(gpu, slot, VAE_DIM * LATENT_CH * 4);
            let mut emb_b = OwnedBuf::alloc(gpu, slot, VAE_DIM * 4);
            let mut reg = OwnedBuf::alloc(gpu, slot, REGISTERS * VAE_DIM * 4);
            let out = OwnedBuf::alloc(gpu, slot, seq * VAE_DIM * 4);
            for v in z.as_mut_slice::<f32>(LATENT_CH * patches) {
                *v = rng_float(&mut rng);
            }
            for v in pqc_w.as_mut_slice::<f32>(LATENT_CH * LATENT_CH) {
                *v = rng_float(&mut rng) * 0.2;
            }
            for v in pqc_b.as_mut_slice::<f32>(LATENT_CH) {
                *v = rng_float(&mut rng) * 0.1;
            }
            for v in emb_w.as_mut_slice::<f32>(VAE_DIM * LATENT_CH) {
                *v = rng_float(&mut rng) * 0.2;
            }
            for v in emb_b.as_mut_slice::<f32>(VAE_DIM) {
                *v = rng_float(&mut rng) * 0.1;
            }
            for v in reg.as_mut_slice::<f32>(REGISTERS * VAE_DIM) {
                *v = rng_float(&mut rng);
            }

            let ep = VaeEmbedParam {
                h_lat: h_lat as u32,
                w_lat: w_lat as u32,
            };
            // SAFETY: Bound buffers cover `seq * VAE_DIM` output and weights through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_emb);
                gpu_bind_buffer(&raw mut cmd, 0, z.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, pqc_w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, pqc_b.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, emb_w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, emb_b.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 5, reg.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 6, out.as_ptr(), 0);
                copy_param(&raw mut cmd, 7, &ep);
                gpu_run_kernel(&raw mut cmd, seq as u32, 1, 1, EMBED_THREADS, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            let zf = z.as_slice::<f32>(LATENT_CH * patches);
            let pw = pqc_w.as_slice::<f32>(LATENT_CH * LATENT_CH);
            let pb = pqc_b.as_slice::<f32>(LATENT_CH);
            let ew = emb_w.as_slice::<f32>(VAE_DIM * LATENT_CH);
            let eb = emb_b.as_slice::<f32>(VAE_DIM);
            let rf = reg.as_slice::<f32>(REGISTERS * VAE_DIM);
            let of = out.as_slice::<f32>(seq * VAE_DIM);
            let mut emb_ok = true;
            for r in 0..seq {
                if r < patches {
                    let mut zp = [0.0_f32; LATENT_CH];
                    for (c, zpv) in zp.iter_mut().enumerate() {
                        let mut acc = pb[c];
                        for k in 0..LATENT_CH {
                            acc += pw[c * LATENT_CH + k] * zf[k * patches + r];
                        }
                        *zpv = acc;
                    }
                    for c in 0..VAE_DIM {
                        let mut acc = eb[c];
                        for (k, &zpv) in zp.iter().enumerate() {
                            acc += ew[c * LATENT_CH + k] * zpv;
                        }
                        if (of[r * VAE_DIM + c] - acc).abs() > FP32_TOL {
                            emb_ok = false;
                        }
                    }
                } else if r < patches + REGISTERS {
                    let reg_row = &rf[(r - patches) * VAE_DIM..(r - patches + 1) * VAE_DIM];
                    let out_row = &of[r * VAE_DIM..(r + 1) * VAE_DIM];
                    if out_row.iter().zip(reg_row.iter()).any(|(&a, &b)| a != b) {
                        emb_ok = false;
                    }
                } else if of[r * VAE_DIM..(r + 1) * VAE_DIM].iter().any(|&v| v != 0.0) {
                    emb_ok = false;
                }
            }
            record_check(
                failures,
                emb_ok,
                "VAE tile embedding runs post_quant_conv, x_embedder and suffix tokens",
            );
        }
    }

    /// Tests head-interleaved QKV split, non-affine QK-Norm, 2D RoPE, and 16-head FlashAttention.
    fn test_vae_heads_and_attention(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_heads = find_kernel(gpu, c"minimax_h3_vae_heads");
        let k_attend = find_kernel(gpu, c"minimax_h3_vae_attend");
        let h_lat = 10usize;
        let w_lat = 13usize;
        let patches = h_lat * w_lat;
        let seq = patches + SUFFIX;
        let padded = seq.div_ceil(TILE_M) * TILE_M;
        let mut rng = 0x99AA_BBCC_u32;

        let mut qkv = OwnedBuf::alloc(gpu, slot, seq * 3 * VAE_DIM * 4);
        let mut inv = OwnedBuf::alloc(gpu, slot, FREQ_PER_AXIS * 4);
        let qh = OwnedBuf::alloc(gpu, slot, HEADS * padded * HEAD_DIM * 2);
        let kh = OwnedBuf::alloc(gpu, slot, HEADS * padded * HEAD_DIM * 2);
        let vh = OwnedBuf::alloc(gpu, slot, HEADS * padded * HEAD_DIM * 2);
        let out = OwnedBuf::alloc(gpu, slot, seq * VAE_DIM * 4);
        for v in qkv.as_mut_slice::<f32>(seq * 3 * VAE_DIM) {
            *v = rng_float(&mut rng);
        }
        for (i, iv) in inv
            .as_mut_slice::<f32>(FREQ_PER_AXIS)
            .iter_mut()
            .enumerate()
        {
            *iv = (1.0 / 100.0_f64.powf(i as f64 / FREQ_PER_AXIS as f64)) as f32;
        }

        let hp = VaeHeadsParam {
            rows: seq as u32,
            padded: padded as u32,
            h_lat: h_lat as u32,
            w_lat: w_lat as u32,
            eps: NORM_EPS,
        };
        let ap = VaeAttendParam {
            rows: seq as u32,
            padded: padded as u32,
        };
        // SAFETY: Bound buffers cover padded FP16 head arrays and remain live past `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, qkv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, inv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, qh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, kh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, vh.as_ptr(), 0);
            copy_param(&raw mut cmd, 5, &hp);
            gpu_run_kernel(
                &raw mut cmd,
                (3 * HEADS) as u32,
                padded as u32,
                1,
                HEADS_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, qh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, kh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, vh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, out.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &ap);
            gpu_run_kernel(
                &raw mut cmd,
                (seq as u32).div_ceil(ATTN_GROUP_ROWS) * HEADS as u32,
                1,
                1,
                ATTN_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let qkvf = qkv.as_slice::<f32>(seq * 3 * VAE_DIM);
        let invf = inv.as_slice::<f32>(FREQ_PER_AXIS);
        let qh16 = qh.as_slice::<u16>(HEADS * padded * HEAD_DIM);
        let kh16 = kh.as_slice::<u16>(HEADS * padded * HEAD_DIM);
        let vh16 = vh.as_slice::<u16>(HEADS * padded * HEAD_DIM);
        let check_rows = [0usize, 13, 63, 71, 127, 130, 134];
        let mut rope_ok = true;
        for r in check_rows {
            for h in (0..HEADS).step_by(5) {
                for kind in 0..2 {
                    let base = r * (3 * VAE_DIM) + (h * 3 + kind) * HEAD_DIM;
                    let src = &qkvf[base..base + HEAD_DIM];
                    let ss: f32 = src.iter().map(|&v| v * v).sum();
                    let inv_r = 1.0 / (ss / HEAD_DIM as f32 + NORM_EPS).sqrt();
                    let mut normed = [0.0_f32; HEAD_DIM];
                    for (nv, &sv) in normed.iter_mut().zip(src.iter()) {
                        *nv = sv * inv_r;
                    }
                    let mut expected = normed;
                    if r < patches {
                        let py = r / w_lat;
                        let px = r % w_lat;
                        let cy = ((py as f32 + 0.5) / h_lat as f32) * 2.0 - 1.0;
                        let cx = ((px as f32 + 0.5) / w_lat as f32) * 2.0 - 1.0;
                        for p in 0..ROT_PAIRS {
                            let coord = if p < FREQ_PER_AXIS { cy } else { cx };
                            let fi = if p < FREQ_PER_AXIS {
                                p
                            } else {
                                p - FREQ_PER_AXIS
                            };
                            let (s, c) = (TWO_PI * coord * invf[fi]).sin_cos();
                            expected[p] = normed[p] * c - normed[p + ROT_PAIRS] * s;
                            expected[p + ROT_PAIRS] = normed[p + ROT_PAIRS] * c + normed[p] * s;
                        }
                    }
                    let dbase = (h * padded + r) * HEAD_DIM;
                    let dst = if kind == 0 {
                        &qh16[dbase..dbase + HEAD_DIM]
                    } else {
                        &kh16[dbase..dbase + HEAD_DIM]
                    };
                    for (&gv, &ev) in dst.iter().zip(expected.iter()) {
                        if (f16_to_f32(gv) - ev).abs() > 1e-2 {
                            rope_ok = false;
                        }
                    }
                }
            }
        }
        for r in seq..padded {
            if f16_to_f32(qh16[r * HEAD_DIM]) != 0.0
                || f16_to_f32(kh16[r * HEAD_DIM]) != 0.0
                || f16_to_f32(vh16[r * HEAD_DIM]) != 0.0
            {
                rope_ok = false;
            }
        }
        record_check(
            failures,
            rope_ok,
            "VAE QKV split, non-affine QK-Norm and 2D partial RoPE match CPU",
        );

        let mut attn_ok = true;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let mut scores = [0.0_f32; 256];
        let outf = out.as_slice::<f32>(seq * VAE_DIM);
        for h in (0..HEADS).step_by(5) {
            for r in check_rows {
                let qr = &qh16[(h * padded + r) * HEAD_DIM..(h * padded + r + 1) * HEAD_DIM];
                let mut max_s = f32::NEG_INFINITY;
                for (j, sc) in scores[..seq].iter_mut().enumerate() {
                    let kr = &kh16[(h * padded + j) * HEAD_DIM..(h * padded + j + 1) * HEAD_DIM];
                    let mut dot = 0.0_f32;
                    for (&qv, &kv) in qr.iter().zip(kr.iter()) {
                        dot += f16_to_f32(qv) * f16_to_f32(kv);
                    }
                    *sc = dot * scale;
                    if *sc > max_s {
                        max_s = *sc;
                    }
                }
                let mut denom = 0.0_f32;
                for sc in &mut scores[..seq] {
                    *sc = (*sc - max_s).exp();
                    denom += *sc;
                }
                let got_row = &outf[r * VAE_DIM + h * HEAD_DIM..r * VAE_DIM + (h + 1) * HEAD_DIM];
                for (d, &gv) in got_row.iter().enumerate() {
                    let mut acc = 0.0_f32;
                    for (j, &sc) in scores[..seq].iter().enumerate() {
                        acc += sc * f16_to_f32(vh16[(h * padded + j) * HEAD_DIM + d]);
                    }
                    let ref_val = acc / denom;
                    if !gv.is_finite() || (gv - ref_val).abs() > FP16_TOL {
                        attn_ok = false;
                    }
                }
            }
        }
        record_check(
            failures,
            attn_ok,
            "VAE bidirectional 16-head FlashAttention matches CPU reference",
        );
    }

    /// Tests 2D GroupNorm+SiLU and reflect-padded `im2col_f16` + `mm_f16` encoder convolutions.
    fn test_encoder_kernels(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_gn = find_kernel(gpu, c"minimax_h3_groupnorm_silu");
        let k_i2c = find_kernel(gpu, c"minimax_h3_im2col_f16");
        let k_mm = find_kernel(gpu, c"minimax_h3_mm_f16");
        let mut rng = 0x51A2_B3C4_u32;

        {
            let hw = 17 * 13;
            let ch = 128usize;
            let groups = 32usize;
            let gn_eps = 1e-6_f32;
            let mut gx = OwnedBuf::alloc(gpu, slot, hw * ch * 4);
            let mut gw = OwnedBuf::alloc(gpu, slot, ch * 4);
            let mut gb = OwnedBuf::alloc(gpu, slot, ch * 4);
            let gy = OwnedBuf::alloc(gpu, slot, hw * ch * 4);
            for v in gx.as_mut_slice::<f32>(hw * ch) {
                *v = 2.0 * rng_float(&mut rng) + 0.3;
            }
            for c in 0..ch {
                gw.as_mut_slice::<f32>(ch)[c] = 0.5 + rng_float(&mut rng);
                gb.as_mut_slice::<f32>(ch)[c] = 0.25 * rng_float(&mut rng);
            }
            let gnp = GroupNormParam {
                hw: hw as u32,
                channels: ch as u32,
                groups: groups as u32,
                eps: gn_eps,
            };
            // SAFETY: Bound buffers hold `hw * ch` and `ch` floats through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_gn);
                gpu_bind_buffer(&raw mut cmd, 0, gx.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, gw.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, gb.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, gy.as_ptr(), 0);
                copy_param(&raw mut cmd, 4, &gnp);
                gpu_run_kernel(&raw mut cmd, groups as u32, 1, 1, NORM_THREADS, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            let gxp = gx.as_slice::<f32>(hw * ch);
            let gwp = gw.as_slice::<f32>(ch);
            let gbp = gb.as_slice::<f32>(ch);
            let gyp = gy.as_slice::<f32>(hw * ch);
            let mut worst_gn = 0.0_f32;
            let gc = ch / groups;
            let count = (hw * gc) as f64;
            for g in 0..groups {
                let mut sum = 0.0_f64;
                for p in 0..hw {
                    for k in 0..gc {
                        sum += f64::from(gxp[p * ch + g * gc + k]);
                    }
                }
                let mean = sum / count;
                let mut sq = 0.0_f64;
                for p in 0..hw {
                    for k in 0..gc {
                        let d = f64::from(gxp[p * ch + g * gc + k]) - mean;
                        sq += d * d;
                    }
                }
                let inv = 1.0 / (sq / count + f64::from(gn_eps)).sqrt();
                for p in 0..hw {
                    for k in 0..gc {
                        let c = g * gc + k;
                        let v =
                            gwp[c] * ((f64::from(gxp[p * ch + c]) - mean) * inv) as f32 + gbp[c];
                        let ref_val = v / (1.0 + (-v).exp());
                        worst_gn = worst_gn.max((gyp[p * ch + c] - ref_val).abs());
                    }
                }
            }
            record_check(
                failures,
                worst_gn < FP32_TOL,
                "minimax_h3_groupnorm_silu matches CPU GroupNorm + SiLU reference",
            );
        }

        let cases = [
            ConvCase {
                in_h: 8,
                in_w: 10,
                cin: 3,
                cout: 64,
                ksize: 3,
                stride: 1,
                pad: 1,
                label: "3x3 reflect-padded conv (cin=3, k padded to 64) matches CPU",
            },
            ConvCase {
                in_h: 8,
                in_w: 10,
                cin: 16,
                cout: 64,
                ksize: 3,
                stride: 2,
                pad: 0,
                label: "stride-2 Downsample3D conv (right/bottom reflect pad) matches CPU",
            },
            ConvCase {
                in_h: 6,
                in_w: 8,
                cin: 48,
                cout: 48,
                ksize: 1,
                stride: 1,
                pad: 0,
                label: "1x1 quant_conv (48->48 padded to 64) matches CPU",
            },
        ];

        for case in cases {
            let (ih, iw, cin, cout) = (case.in_h, case.in_w, case.cin, case.cout);
            let (ks, st, pd) = (case.ksize, case.stride, case.pad);
            let oh = ih / st;
            let ow = iw / st;
            let k_raw = ks * ks * cin;
            let k_pad = k_raw.div_ceil(64) * 64;
            let n_pad = cout.div_ceil(64) * 64;
            let m = oh * ow;
            let m_pad = m.div_ceil(TILE_M) * TILE_M;

            let mut x = OwnedBuf::alloc(gpu, slot, ih * iw * cin * 4);
            let mut w = OwnedBuf::alloc(gpu, slot, n_pad * k_pad * 2);
            let mut b = OwnedBuf::alloc(gpu, slot, cout * 4);
            let im2col = OwnedBuf::alloc(gpu, slot, m_pad * k_pad * 2);
            let y = OwnedBuf::alloc(gpu, slot, m * cout * 4);

            w.zero();
            for v in x.as_mut_slice::<f32>(ih * iw * cin) {
                *v = 0.5 * rng_float(&mut rng);
            }
            for co in 0..cout {
                b.as_mut_slice::<f32>(cout)[co] = 0.25 * rng_float(&mut rng);
                let wrow =
                    &mut w.as_mut_slice::<u16>(n_pad * k_pad)[co * k_pad..co * k_pad + k_raw];
                for wv in wrow {
                    *wv = f32_to_f16(0.4 * rng_float(&mut rng));
                }
            }

            let ip = Im2ColParam {
                in_h: ih as u32,
                in_w: iw as u32,
                cin: cin as u32,
                out_w: ow as u32,
                out_y0: 0,
                strip_h: oh as u32,
                ksize: ks as u32,
                stride: st as u32,
                pad_t: pd as u32,
                pad_l: pd as u32,
                k_padded: k_pad as u32,
            };
            let mp = F16MMParam {
                m: m as u32,
                n: cout as u32,
                k: k_pad as u32,
                ldy: cout as u32,
                has_bias: 1,
            };
            // SAFETY: Bound buffers cover padded im2col and FP16 weight dimensions through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_i2c);
                gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, im2col.as_ptr(), 0);
                copy_param(&raw mut cmd, 2, &ip);
                gpu_run_kernel(
                    &raw mut cmd,
                    (k_pad as u32).div_ceil(ELEM_THREADS),
                    m_pad as u32,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );

                gpu_select_kernel(&raw mut cmd, k_mm);
                gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, im2col.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, b.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, y.as_ptr(), 0);
                copy_param(&raw mut cmd, 4, &mp);
                gpu_run_kernel(
                    &raw mut cmd,
                    cout.div_ceil(TILE_N) as u32,
                    (m_pad / TILE_M) as u32,
                    1,
                    MM_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            let xp = x.as_slice::<f32>(ih * iw * cin);
            let wp = w.as_slice::<u16>(n_pad * k_pad);
            let bp = b.as_slice::<f32>(cout);
            let yp = y.as_slice::<f32>(m * cout);
            let mut worst = 0.0_f32;
            for oy in 0..oh {
                for ox in 0..ow {
                    for co in 0..cout {
                        let mut acc = bp[co];
                        for ky in 0..ks {
                            let iy = reflect_coord((oy * st + ky) as isize - pd as isize, ih);
                            for kx in 0..ks {
                                let ix = reflect_coord((ox * st + kx) as isize - pd as isize, iw);
                                let tap = ky * ks + kx;
                                for c in 0..cin {
                                    let xv = f16_to_f32(f32_to_f16(xp[(iy * iw + ix) * cin + c]));
                                    let wv = f16_to_f32(wp[co * k_pad + tap * cin + c]);
                                    acc += xv * wv;
                                }
                            }
                        }
                        worst = worst.max((yp[(oy * ow + ox) * cout + co] - acc).abs());
                    }
                }
            }
            record_check(failures, worst < FP16_TOL, case.label);
        }
    }

    /// Runs every MiniMax-H3 image VAE check and returns the failure count.
    pub(super) fn run(gpu: *mut Gpu, slot: *mut MemorySlot) -> usize {
        let mut failures = 0usize;
        test_split_tiles(&mut failures);
        test_decoder_inputs(gpu, slot, &mut failures);
        test_f16_matmul(gpu, slot, &mut failures);
        test_norms_and_embed(gpu, slot, &mut failures);
        test_vae_heads_and_attention(gpu, slot, &mut failures);
        test_encoder_kernels(gpu, slot, &mut failures);
        failures
    }
}

/// Audio VAE kernel checks ported from `tests/gpu/minimax_h3_audio_vae.c`.
mod audio_vae_test {
    use super::{OwnedBuf, copy_param, find_kernel, lcg_float, record_check};
    use eremite_core::gpu::{
        Gpu, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_run_kernel, gpu_select_kernel, gpu_sync,
    };
    use eremite_core::memory::MemorySlot;

    /// SIMD lane width used along the temporal axis in 1D convolutions.
    const SIMD_W: u32 = 32;
    /// Output channels per threadgroup in 1D convolutions.
    const CONV_TILE_CO: u32 = 32;
    /// Threads per threadgroup for 1D convolutions.
    const CONV_THREADS: u32 = 128;
    /// Row tile height for `minimax_h3_audio_linear_f32`.
    const LIN_TILE_M: u32 = 64;
    /// Column tile width for `minimax_h3_audio_linear_f32`.
    const LIN_TILE_N: u32 = 32;
    /// Threads per threadgroup for `minimax_h3_audio_linear_f32`.
    const LIN_THREADS: u32 = 128;
    /// Temporal tile width for fused `act1d_snakebeta`.
    const ACT_TILE_T: u32 = 256;
    /// FIR filter tap count for anti-aliased SnakeBeta resampling.
    const ACT_K: usize = 12;
    /// Upsampling/downsampling ratio inside `act1d_snakebeta`.
    const ACT_RATIO: usize = 2;
    /// Symmetric replicate padding before `UpSample1d`.
    const ACT_UP_PAD: usize = 5;
    /// Front crop applied after `UpSample1d` transposed convolution.
    const ACT_UP_CROP: usize = 15;
    /// Left replicate padding before `DownSample1d`.
    const ACT_DOWN_PAD_L: usize = 5;
    /// Right replicate padding before `DownSample1d`.
    const ACT_DOWN_PAD_R: usize = 6;
    /// Attention head count in `minimax_h3_audio_causal_attn_pool`.
    const ATTN_HEADS: usize = 8;
    /// Dimension per head in `minimax_h3_audio_causal_attn_pool`.
    const ATTN_HEAD_DIM: usize = 256;
    /// Output width after 8-way average pooling.
    const ATTN_OUT_DIM: usize = 32;
    /// Average pooling factor per output channel.
    const ATTN_POOL: usize = 8;
    /// Q, K, V packed parts per frame row.
    const ATTN_QKV_PARTS: usize = 3;
    /// Threads per threadgroup for causal attention pooling.
    const ATTN_THREADS: u32 = 256;
    /// Threads per threadgroup for 1D elementwise helpers.
    const ELEM_THREADS: u32 = 64;
    /// Square tile side length for 2D transpose.
    const TRANS_TILE: u32 = 16;
    /// Denominator epsilon in Snake1d and SnakeBeta.
    const SNAKE_EPS: f32 = 1e-9;
    /// Scaled dot-product factor `1 / sqrt(256)`.
    const ATTN_SCALE: f32 = 0.0625;
    /// Cubic coefficient for tanh-approximated GELU.
    const GELU_COEF: f32 = 0.044_715;
    /// Leading factor `0.5` for GELU.
    const HALF: f32 = 0.5;
    /// Maximum allowed absolute FP32 error.
    const FP32_TOL: f32 = 1e-4;
    /// Lower waveform clamp bound.
    const CLAMP_LO: f32 = -1.0;
    /// Upper waveform clamp bound.
    const CLAMP_HI: f32 = 1.0;

    /// Parameters passed to `minimax_h3_audio_conv1d`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AudioConv1dParam {
        /// Input channels.
        c_in: u32,
        /// Output channels.
        c_out: u32,
        /// Input length.
        l_in: u32,
        /// Output length.
        l_out: u32,
        /// Kernel width.
        k: u32,
        /// Temporal stride.
        stride: u32,
        /// Zero padding on each side.
        pad: u32,
        /// Kernel dilation factor.
        dilation: u32,
        /// Non-zero when bias is added.
        has_bias: u32,
        /// Non-zero when residual is added.
        add_res: u32,
        /// Center crop offset on each side of the residual input.
        res_crop: u32,
        /// Non-zero to clamp output to `[-1, 1]`.
        clamp_out: u32,
    }

    /// Parameters passed to `minimax_h3_audio_conv_transpose1d`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AudioConvT1dParam {
        /// Input channels.
        c_in: u32,
        /// Output channels.
        c_out: u32,
        /// Input length.
        l_in: u32,
        /// Output length.
        l_out: u32,
        /// Kernel width.
        k: u32,
        /// Temporal stride.
        stride: u32,
        /// Symmetric output padding crop.
        pad: u32,
    }

    /// Parameters passed to `minimax_h3_audio_snake1d` and `minimax_h3_audio_act1d_snakebeta`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AudioChLenParam {
        /// Channel count.
        channels: u32,
        /// Sequence length.
        length: u32,
    }

    /// Parameters passed to `minimax_h3_audio_affine_ch`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AudioAffineParam {
        /// Channel count.
        channels: u32,
        /// Sequence length.
        length: u32,
        /// Mode flag (`0` denormalize, `1` normalize).
        invert: u32,
    }

    /// Parameters passed to `minimax_h3_audio_transpose`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AudioTransposeParam {
        /// Input row count.
        rows: u32,
        /// Input column count.
        cols: u32,
    }

    /// Parameters passed to `minimax_h3_audio_linear_f32`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AudioLinearParam {
        /// Row count.
        m: u32,
        /// Output width.
        n: u32,
        /// Input width.
        k: u32,
        /// Bias flag.
        has_bias: u32,
        /// Residual add flag.
        add_res: u32,
    }

    /// Parameters passed to `minimax_h3_audio_geglu_tanh`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AudioGeGluParam {
        /// Element count.
        n: u32,
    }

    /// Parameters passed to `minimax_h3_audio_causal_attn_pool`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AudioCausalAttnParam {
        /// Sequence length.
        seq_len: u32,
    }

    /// Tests dilated, strided, residual-cropped, and clamped 1D convolutions.
    fn test_conv1d(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_conv = find_kernel(gpu, c"minimax_h3_audio_conv1d");
        let mut rng = 0x1020_3040_u32;

        let ci = 19usize;
        let co = 37usize;
        let li = 45usize;
        let k = 7usize;
        let stride = 1usize;
        let dil = 3usize;
        let pad = 9usize;
        let lo = (li + 2 * pad - dil * (k - 1) - 1) / stride + 1;
        let crop = 2usize;
        let l_res = lo + 2 * crop;

        let mut bx = OwnedBuf::alloc(gpu, slot, ci * li * 4);
        let mut bw = OwnedBuf::alloc(gpu, slot, co * ci * k * 4);
        let mut bb = OwnedBuf::alloc(gpu, slot, co * 4);
        let mut br = OwnedBuf::alloc(gpu, slot, co * l_res * 4);
        let by = OwnedBuf::alloc(gpu, slot, co * lo * 4);

        for v in bx.as_mut_slice::<f32>(ci * li) {
            *v = lcg_float(&mut rng);
        }
        for v in bw.as_mut_slice::<f32>(co * ci * k) {
            *v = lcg_float(&mut rng) * 0.25;
        }
        for v in bb.as_mut_slice::<f32>(co) {
            *v = lcg_float(&mut rng);
        }
        for v in br.as_mut_slice::<f32>(co * l_res) {
            *v = lcg_float(&mut rng);
        }

        let p = AudioConv1dParam {
            c_in: ci as u32,
            c_out: co as u32,
            l_in: li as u32,
            l_out: lo as u32,
            k: k as u32,
            stride: stride as u32,
            pad: pad as u32,
            dilation: dil as u32,
            has_bias: 1,
            add_res: 1,
            res_crop: crop as u32,
            clamp_out: 0,
        };
        // SAFETY: All bound buffers match case 1 dimensions and remain live past `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_conv);
            gpu_bind_buffer(&raw mut cmd, 0, bx.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bb.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, br.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, by.as_ptr(), 0);
            copy_param(&raw mut cmd, 5, &p);
            gpu_run_kernel(
                &raw mut cmd,
                (lo as u32).div_ceil(SIMD_W),
                (co as u32).div_ceil(CONV_TILE_CO),
                1,
                CONV_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let x = bx.as_slice::<f32>(ci * li);
        let w = bw.as_slice::<f32>(co * ci * k);
        let b = bb.as_slice::<f32>(co);
        let r = br.as_slice::<f32>(co * l_res);
        let y = by.as_slice::<f32>(co * lo);
        let mut max_err = 0.0_f32;
        for o in 0..co {
            for t in 0..lo {
                let mut acc = b[o];
                for c in 0..ci {
                    for ki in 0..k {
                        let ti = (t * stride + ki * dil) as isize - pad as isize;
                        if (0..li as isize).contains(&ti) {
                            acc += w[(o * ci + c) * k + ki] * x[c * li + ti as usize];
                        }
                    }
                }
                acc += r[o * l_res + t + crop];
                max_err = max_err.max((y[o * lo + t] - acc).abs());
            }
        }
        record_check(
            failures,
            max_err < FP32_TOL,
            "conv1d dilated + bias + cropped residual matches",
        );

        // Case 2: strided conv1d without bias and with [-1, 1] output clamp.
        let ci2 = 8usize;
        let co2 = 1usize;
        let li2 = 50usize;
        let k2 = 10usize;
        let s2 = 5usize;
        let pad2 = 3usize;
        let lo2 = (li2 + 2 * pad2 - (k2 - 1) - 1) / s2 + 1;
        let p2 = AudioConv1dParam {
            c_in: ci2 as u32,
            c_out: co2 as u32,
            l_in: li2 as u32,
            l_out: lo2 as u32,
            k: k2 as u32,
            stride: s2 as u32,
            pad: pad2 as u32,
            dilation: 1,
            has_bias: 0,
            add_res: 0,
            res_crop: 0,
            clamp_out: 1,
        };
        // SAFETY: Reused buffers strictly exceed case 2 element counts (`400 <= 855`, `80 <= 4921`).
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_conv);
            gpu_bind_buffer(&raw mut cmd, 0, bx.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bb.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, br.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, by.as_ptr(), 0);
            copy_param(&raw mut cmd, 5, &p2);
            gpu_run_kernel(
                &raw mut cmd,
                (lo2 as u32).div_ceil(SIMD_W),
                (co2 as u32).div_ceil(CONV_TILE_CO),
                1,
                CONV_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let y2 = by.as_slice::<f32>(lo2);
        let mut max_err2 = 0.0_f32;
        for (t, &yt) in y2.iter().enumerate() {
            let mut acc = 0.0_f32;
            for c in 0..ci2 {
                for ki in 0..k2 {
                    let ti = (t * s2 + ki) as isize - pad2 as isize;
                    if (0..li2 as isize).contains(&ti) {
                        acc += w[c * k2 + ki] * x[c * li2 + ti as usize];
                    }
                }
            }
            acc = acc.clamp(CLAMP_LO, CLAMP_HI);
            max_err2 = max_err2.max((yt - acc).abs());
        }
        record_check(
            failures,
            max_err2 < FP32_TOL,
            "conv1d strided + no-bias + clamp matches",
        );
    }

    /// Tests 1D transposed convolution for both BigVGAN geometries (`s=5/k=9`, `s=2/k=4`).
    fn test_conv_transpose1d(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_ct = find_kernel(gpu, c"minimax_h3_audio_conv_transpose1d");
        let mut rng = 0x2030_4050_u32;
        // Include a single sample and channel counts on both sides of the tile boundary.
        let configs = [
            (5usize, 9usize, 2usize, 39usize, 37usize),
            (2, 4, 1, 39, 37),
            (5, 9, 2, 1, CONV_TILE_CO as usize),
            (2, 4, 1, 2, CONV_TILE_CO as usize - 1),
        ];
        let mut all_ok = true;

        for (s, k, pad, li, co) in configs {
            let ci = 23usize;
            let lo = (li - 1) * s - 2 * pad + k;

            let mut bx = OwnedBuf::alloc(gpu, slot, ci * li * 4);
            let mut bw = OwnedBuf::alloc(gpu, slot, ci * co * k * 4);
            let mut bb = OwnedBuf::alloc(gpu, slot, co * 4);
            let by = OwnedBuf::alloc(gpu, slot, co * lo * 4);

            for v in bx.as_mut_slice::<f32>(ci * li) {
                *v = lcg_float(&mut rng);
            }
            for v in bw.as_mut_slice::<f32>(ci * co * k) {
                *v = lcg_float(&mut rng) * 0.25;
            }
            for v in bb.as_mut_slice::<f32>(co) {
                *v = lcg_float(&mut rng);
            }

            let p = AudioConvT1dParam {
                c_in: ci as u32,
                c_out: co as u32,
                l_in: li as u32,
                l_out: lo as u32,
                k: k as u32,
                stride: s as u32,
                pad: pad as u32,
            };
            let t_slots = (lo as u32).div_ceil(s as u32);
            // SAFETY: Bound buffers match `AudioConvT1dParam` sizes and live past `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_ct);
                gpu_bind_buffer(&raw mut cmd, 0, bx.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, bw.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, bb.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, by.as_ptr(), 0);
                copy_param(&raw mut cmd, 4, &p);
                gpu_run_kernel(
                    &raw mut cmd,
                    t_slots.div_ceil(SIMD_W),
                    (co as u32).div_ceil(CONV_TILE_CO),
                    s as u32,
                    CONV_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            let x = bx.as_slice::<f32>(ci * li);
            let w = bw.as_slice::<f32>(ci * co * k);
            let b = bb.as_slice::<f32>(co);
            let y = by.as_slice::<f32>(co * lo);
            let mut ref_out = vec![0.0_f32; co * lo];
            for (o, &bo) in b.iter().enumerate() {
                ref_out[o * lo..(o + 1) * lo].fill(bo);
            }
            for c in 0..ci {
                for ti in 0..li {
                    let xv = x[c * li + ti];
                    for o in 0..co {
                        for ki in 0..k {
                            let to = (ti * s + ki) as isize - pad as isize;
                            if (0..lo as isize).contains(&to) {
                                ref_out[o * lo + to as usize] += xv * w[(c * co + o) * k + ki];
                            }
                        }
                    }
                }
            }
            if y.iter()
                .zip(ref_out.iter())
                .any(|(&yv, &rv)| !yv.is_finite() || (yv - rv).abs() > FP32_TOL)
            {
                all_ok = false;
            }
        }
        record_check(
            failures,
            all_ok,
            "conv_transpose1d s=5/k=9 and s=2/k=4 match scatter CPU ref",
        );
    }

    /// Tests Snake1d and fused anti-aliased `act1d_snakebeta` across lengths `301` and `1`.
    fn test_activations(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_snake = find_kernel(gpu, c"minimax_h3_audio_snake1d");
        let k_act = find_kernel(gpu, c"minimax_h3_audio_act1d_snakebeta");
        let mut rng = 0x3040_5060_u32;
        let lengths = [301usize, 1];
        let ch = 9usize;
        let mut snake_ok = true;
        let mut act_ok = true;

        for len in lengths {
            let mut bx = OwnedBuf::alloc(gpu, slot, ch * len * 4);
            let mut ba = OwnedBuf::alloc(gpu, slot, ch * 4);
            let mut bb = OwnedBuf::alloc(gpu, slot, ch * 4);
            let mut bfu = OwnedBuf::alloc(gpu, slot, ACT_K * 4);
            let mut bfd = OwnedBuf::alloc(gpu, slot, ACT_K * 4);
            let by = OwnedBuf::alloc(gpu, slot, ch * len * 4);

            for v in bx.as_mut_slice::<f32>(ch * len) {
                *v = lcg_float(&mut rng);
            }
            for c in 0..ch {
                ba.as_mut_slice::<f32>(ch)[c] = lcg_float(&mut rng) * 0.7;
                bb.as_mut_slice::<f32>(ch)[c] = lcg_float(&mut rng) * 0.7;
            }
            // Non-symmetric filter taps catch tap-reversal bugs.
            for k in 0..ACT_K {
                bfu.as_mut_slice::<f32>(ACT_K)[k] =
                    0.05 + 0.02 * k as f32 + 0.03 * lcg_float(&mut rng);
                bfd.as_mut_slice::<f32>(ACT_K)[k] =
                    0.04 + 0.015 * k as f32 + 0.03 * lcg_float(&mut rng);
            }

            let sp = AudioChLenParam {
                channels: ch as u32,
                length: len as u32,
            };
            // SAFETY: Bound buffers hold `ch * len` and `ch` floats through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_snake);
                gpu_bind_buffer(&raw mut cmd, 0, bx.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, ba.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, by.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &sp);
                gpu_run_kernel(
                    &raw mut cmd,
                    (len as u32).div_ceil(ELEM_THREADS),
                    ch as u32,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            let x = bx.as_slice::<f32>(ch * len);
            let a = ba.as_slice::<f32>(ch);
            let b = bb.as_slice::<f32>(ch);
            let fu = bfu.as_slice::<f32>(ACT_K);
            let fd = bfd.as_slice::<f32>(ACT_K);
            {
                let y = by.as_slice::<f32>(ch * len);
                for c in 0..ch {
                    for t in 0..len {
                        let v = x[c * len + t];
                        let s = (a[c] * v).sin();
                        let ref_val = v + (s * s) / (a[c] + SNAKE_EPS);
                        if (y[c * len + t] - ref_val).abs() > FP32_TOL {
                            snake_ok = false;
                        }
                    }
                }
            }

            // SAFETY: Bound buffers include 12-tap upsample/downsample filters through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_act);
                gpu_bind_buffer(&raw mut cmd, 0, bx.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, ba.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, bb.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, bfu.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, bfd.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 5, by.as_ptr(), 0);
                copy_param(&raw mut cmd, 6, &sp);
                gpu_run_kernel(
                    &raw mut cmd,
                    (len as u32).div_ceil(ACT_TILE_T),
                    ch as u32,
                    1,
                    ACT_TILE_T,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            // Literal 3-step reference: UpSample1d -> SnakeBeta -> DownSample1d.
            let y = by.as_slice::<f32>(ch * len);
            let pad_len = len + 2 * ACT_UP_PAD;
            let ct_len = (pad_len - 1) * ACT_RATIO + ACT_K;
            let up_len = len * ACT_RATIO;
            let dp_len = up_len + ACT_DOWN_PAD_L + ACT_DOWN_PAD_R;
            let mut xp = vec![0.0_f32; pad_len];
            let mut ct = vec![0.0_f32; ct_len];
            let mut up = vec![0.0_f32; up_len];
            let mut dp = vec![0.0_f32; dp_len];
            for c in 0..ch {
                for (i, xpv) in xp.iter_mut().enumerate() {
                    let src_t = (i as isize - ACT_UP_PAD as isize).clamp(0, len as isize - 1);
                    *xpv = x[c * len + src_t as usize];
                }
                ct.fill(0.0);
                for (p, &xpv) in xp.iter().enumerate() {
                    for (k, &fuk) in fu.iter().enumerate() {
                        ct[p * ACT_RATIO + k] += xpv * fuk * ACT_RATIO as f32;
                    }
                }
                let ea = a[c].exp();
                let eb = b[c].exp();
                for (j, upv) in up.iter_mut().enumerate() {
                    let v = ct[j + ACT_UP_CROP];
                    let sv = (ea * v).sin();
                    *upv = v + (sv * sv) / (eb + SNAKE_EPS);
                }
                for (i, dpv) in dp.iter_mut().enumerate() {
                    let src_j =
                        (i as isize - ACT_DOWN_PAD_L as isize).clamp(0, up_len as isize - 1);
                    *dpv = up[src_j as usize];
                }
                for t in 0..len {
                    let mut acc = 0.0_f32;
                    for (k, &fdk) in fd.iter().enumerate() {
                        acc += dp[t * ACT_RATIO + k] * fdk;
                    }
                    if (y[c * len + t] - acc).abs() > FP32_TOL {
                        act_ok = false;
                    }
                }
            }
        }
        record_check(failures, snake_ok, "snake1d matches CPU reference");
        record_check(
            failures,
            act_ok,
            "fused act1d_snakebeta matches literal 3-step CPU reference",
        );
    }

    /// Tests helper kernels (`avg3`, `affine_ch`, `transpose`, `linear_f32`, `geglu_tanh`)
    /// and causal 8-head attention pooling.
    fn test_helpers_and_causal_attn(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_avg3 = find_kernel(gpu, c"minimax_h3_audio_avg3");
        let k_aff = find_kernel(gpu, c"minimax_h3_audio_affine_ch");
        let k_tr = find_kernel(gpu, c"minimax_h3_audio_transpose");
        let k_lin = find_kernel(gpu, c"minimax_h3_audio_linear_f32");
        let k_geglu = find_kernel(gpu, c"minimax_h3_audio_geglu_tanh");
        let k_attn = find_kernel(gpu, c"minimax_h3_audio_causal_attn_pool");
        let mut rng = 0x4050_6070_u32;

        let rows = 13usize;
        let cols = 32usize;
        let out_n = 17usize;
        let total = rows * cols;
        let total_u32 = total as u32;
        let mut ba = OwnedBuf::alloc(gpu, slot, total * 4);
        let mut bb = OwnedBuf::alloc(gpu, slot, total * 4);
        let mut bc = OwnedBuf::alloc(gpu, slot, total * 4);
        let bo = OwnedBuf::alloc(gpu, slot, total * 4);
        let mut bm = OwnedBuf::alloc(gpu, slot, rows * 4);
        let mut bs = OwnedBuf::alloc(gpu, slot, rows * 4);
        let mut bw = OwnedBuf::alloc(gpu, slot, out_n * cols * 4);
        let mut bbias = OwnedBuf::alloc(gpu, slot, out_n * 4);
        let mut bres = OwnedBuf::alloc(gpu, slot, rows * out_n * 4);
        let blin = OwnedBuf::alloc(gpu, slot, rows * out_n * 4);

        for i in 0..total {
            ba.as_mut_slice::<f32>(total)[i] = lcg_float(&mut rng);
            bb.as_mut_slice::<f32>(total)[i] = lcg_float(&mut rng);
            bc.as_mut_slice::<f32>(total)[i] = lcg_float(&mut rng);
        }
        for r in 0..rows {
            bm.as_mut_slice::<f32>(rows)[r] = lcg_float(&mut rng);
            bs.as_mut_slice::<f32>(rows)[r] = 0.5 + lcg_float(&mut rng).abs();
        }
        for v in bw.as_mut_slice::<f32>(out_n * cols) {
            *v = lcg_float(&mut rng) * 0.5;
        }
        for v in bbias.as_mut_slice::<f32>(out_n) {
            *v = lcg_float(&mut rng);
        }
        for v in bres.as_mut_slice::<f32>(rows * out_n) {
            *v = lcg_float(&mut rng);
        }

        // SAFETY: All four buffers hold `total` floats through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_avg3);
            gpu_bind_buffer(&raw mut cmd, 0, ba.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bb.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bc.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, bo.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &total_u32);
            gpu_run_kernel(
                &raw mut cmd,
                total_u32.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }
        let a = ba.as_slice::<f32>(total);
        let b = bb.as_slice::<f32>(total);
        let avg_ok = {
            let c = bc.as_slice::<f32>(total);
            let o = bo.as_slice::<f32>(total);
            (0..total).all(|i| (o[i] - (a[i] + b[i] + c[i]) / 3.0).abs() <= FP32_TOL)
        };
        record_check(failures, avg_ok, "avg3 matches CPU reference");

        let ap_f = AudioAffineParam {
            channels: rows as u32,
            length: cols as u32,
            invert: 0,
        };
        let ap_i = AudioAffineParam {
            channels: rows as u32,
            length: cols as u32,
            invert: 1,
        };
        // SAFETY: Round-trips `ba -> bo -> bc` using per-channel mean/std through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_aff);
            gpu_bind_buffer(&raw mut cmd, 0, ba.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bs.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, bo.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &ap_f);
            gpu_run_kernel(
                &raw mut cmd,
                (cols as u32).div_ceil(ELEM_THREADS),
                rows as u32,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            gpu_select_kernel(&raw mut cmd, k_aff);
            gpu_bind_buffer(&raw mut cmd, 0, bo.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bs.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, bc.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &ap_i);
            gpu_run_kernel(
                &raw mut cmd,
                (cols as u32).div_ceil(ELEM_THREADS),
                rows as u32,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }
        let aff_ok = bc
            .as_slice::<f32>(total)
            .iter()
            .zip(a.iter())
            .all(|(&cv, &av)| (cv - av).abs() <= FP32_TOL);
        record_check(
            failures,
            aff_ok,
            "affine_ch denormalize/normalize round-trip matches",
        );

        let tp = AudioTransposeParam {
            rows: rows as u32,
            cols: cols as u32,
        };
        // SAFETY: `ba` and `bo` both hold `rows * cols` floats through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_tr);
            gpu_bind_buffer(&raw mut cmd, 0, ba.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bo.as_ptr(), 0);
            copy_param(&raw mut cmd, 2, &tp);
            gpu_run_kernel(
                &raw mut cmd,
                (cols as u32).div_ceil(TRANS_TILE),
                (rows as u32).div_ceil(TRANS_TILE),
                1,
                TRANS_TILE,
                TRANS_TILE,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }
        let mut tr_ok = true;
        {
            let o = bo.as_slice::<f32>(total);
            for r in 0..rows {
                for cl in 0..cols {
                    if o[cl * rows + r].to_bits() != a[r * cols + cl].to_bits() {
                        tr_ok = false;
                    }
                }
            }
        }
        record_check(failures, tr_ok, "transpose matches CPU reference");

        let lp = AudioLinearParam {
            m: rows as u32,
            n: out_n as u32,
            k: cols as u32,
            has_bias: 1,
            add_res: 1,
        };
        // SAFETY: All bound buffers match `rows x out_n x cols` through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_lin);
            gpu_bind_buffer(&raw mut cmd, 0, ba.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bbias.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, bres.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, blin.as_ptr(), 0);
            copy_param(&raw mut cmd, 5, &lp);
            gpu_run_kernel(
                &raw mut cmd,
                (out_n as u32).div_ceil(LIN_TILE_N),
                (rows as u32).div_ceil(LIN_TILE_M),
                1,
                LIN_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }
        let w = bw.as_slice::<f32>(out_n * cols);
        let bias = bbias.as_slice::<f32>(out_n);
        let res = bres.as_slice::<f32>(rows * out_n);
        let lin = blin.as_slice::<f32>(rows * out_n);
        let mut lin_ok = true;
        for r in 0..rows {
            for cl in 0..out_n {
                let mut acc = bias[cl] + res[r * out_n + cl];
                for ki in 0..cols {
                    acc += a[r * cols + ki] * w[cl * cols + ki];
                }
                if (lin[r * out_n + cl] - acc).abs() > FP32_TOL {
                    lin_ok = false;
                }
            }
        }
        record_check(
            failures,
            lin_ok,
            "linear_f32 with bias and residual matches",
        );

        // Multi-tile linear_f32 crossing both 64-row and 32-col tile boundaries.
        {
            let m2 = 73usize;
            let n2 = 71usize;
            let k2 = 64usize;
            let mut bx2 = OwnedBuf::alloc(gpu, slot, m2 * k2 * 4);
            let mut bw2 = OwnedBuf::alloc(gpu, slot, n2 * k2 * 4);
            let by2 = OwnedBuf::alloc(gpu, slot, m2 * n2 * 4);
            for v in bx2.as_mut_slice::<f32>(m2 * k2) {
                *v = lcg_float(&mut rng);
            }
            for v in bw2.as_mut_slice::<f32>(n2 * k2) {
                *v = lcg_float(&mut rng) * 0.5;
            }
            let lp2 = AudioLinearParam {
                m: m2 as u32,
                n: n2 as u32,
                k: k2 as u32,
                has_bias: 0,
                add_res: 0,
            };
            // SAFETY: Bias and residual reads are gated off by `has_bias=0, add_res=0`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_lin);
                gpu_bind_buffer(&raw mut cmd, 0, bx2.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, bw2.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, bbias.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, bres.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, by2.as_ptr(), 0);
                copy_param(&raw mut cmd, 5, &lp2);
                gpu_run_kernel(
                    &raw mut cmd,
                    (n2 as u32).div_ceil(LIN_TILE_N),
                    (m2 as u32).div_ceil(LIN_TILE_M),
                    1,
                    LIN_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }
            let x2 = bx2.as_slice::<f32>(m2 * k2);
            let w2 = bw2.as_slice::<f32>(n2 * k2);
            let y2 = by2.as_slice::<f32>(m2 * n2);
            let mut lin2_ok = true;
            for r in 0..m2 {
                for cl in 0..n2 {
                    let mut acc = 0.0_f32;
                    for ki in 0..k2 {
                        acc += x2[r * k2 + ki] * w2[cl * k2 + ki];
                    }
                    let got = y2[r * n2 + cl];
                    if !got.is_finite() || (got - acc).abs() > FP32_TOL {
                        lin2_ok = false;
                    }
                }
            }
            record_check(
                failures,
                lin2_ok,
                "linear_f32 multi-tile without bias/residual matches",
            );
        }

        let gp = AudioGeGluParam { n: total_u32 };
        // SAFETY: `ba`, `bb`, and `bo` hold `total` floats through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_geglu);
            gpu_bind_buffer(&raw mut cmd, 0, ba.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bb.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bo.as_ptr(), 0);
            copy_param(&raw mut cmd, 3, &gp);
            gpu_run_kernel(
                &raw mut cmd,
                total_u32.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }
        let sqrt_2_over_pi = core::f64::consts::FRAC_2_PI.sqrt() as f32;
        let o = bo.as_slice::<f32>(total);
        let geglu_ok = (0..total).all(|i| {
            let g = a[i];
            let inner = sqrt_2_over_pi * (g + GELU_COEF * g * g * g);
            let ref_val = HALF * g * (1.0 + inner.tanh()) * b[i];
            (o[i] - ref_val).abs() <= FP32_TOL
        });
        record_check(failures, geglu_ok, "geglu_tanh matches CPU reference");

        // Causal 8-head attention + head mean + 8-way average pool.
        let seq = 17usize;
        let row_w = ATTN_QKV_PARTS * ATTN_HEADS * ATTN_HEAD_DIM;
        let mut bqkv = OwnedBuf::alloc(gpu, slot, seq * row_w * 4);
        let bout = OwnedBuf::alloc(gpu, slot, seq * ATTN_OUT_DIM * 4);
        for v in bqkv.as_mut_slice::<f32>(seq * row_w) {
            *v = lcg_float(&mut rng) * 0.5;
        }
        let cap = AudioCausalAttnParam {
            seq_len: seq as u32,
        };
        // SAFETY: `bqkv` and `bout` hold `seq` rows of `row_w` and `ATTN_OUT_DIM` floats.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_attn);
            gpu_bind_buffer(&raw mut cmd, 0, bqkv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bout.as_ptr(), 0);
            copy_param(&raw mut cmd, 2, &cap);
            gpu_run_kernel(&raw mut cmd, seq as u32, 1, 1, ATTN_THREADS, 1, 1);
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let qkv = bqkv.as_slice::<f32>(seq * row_w);
        let aout = bout.as_slice::<f32>(seq * ATTN_OUT_DIM);
        let kv_step = ATTN_HEADS * ATTN_HEAD_DIM;
        let mut attn_ok = true;
        let mut scores = [0.0_f32; 17];
        for t in 0..seq {
            let mut mean_d = [0.0_f32; ATTN_HEAD_DIM];
            for h in 0..ATTN_HEADS {
                let qp = &qkv[t * row_w + h * ATTN_HEAD_DIM..t * row_w + (h + 1) * ATTN_HEAD_DIM];
                let mut mx = f32::NEG_INFINITY;
                for (s_i, sc) in scores[..=t].iter_mut().enumerate() {
                    let kp = &qkv[s_i * row_w + kv_step + h * ATTN_HEAD_DIM
                        ..s_i * row_w + kv_step + (h + 1) * ATTN_HEAD_DIM];
                    let mut dot = 0.0_f32;
                    for (&qv, &kv) in qp.iter().zip(kp.iter()) {
                        dot += qv * kv;
                    }
                    *sc = dot * ATTN_SCALE;
                    if *sc > mx {
                        mx = *sc;
                    }
                }
                let mut lsum = 0.0_f32;
                for sc in &mut scores[..=t] {
                    *sc = (*sc - mx).exp();
                    lsum += *sc;
                }
                for (d, md) in mean_d.iter_mut().enumerate() {
                    let mut val = 0.0_f32;
                    for (s_i, &sc) in scores[..=t].iter().enumerate() {
                        val += sc * qkv[s_i * row_w + 2 * kv_step + h * ATTN_HEAD_DIM + d];
                    }
                    *md += (val / lsum) / ATTN_HEADS as f32;
                }
            }
            for o_c in 0..ATTN_OUT_DIM {
                let pool: f32 = mean_d[o_c * ATTN_POOL..(o_c + 1) * ATTN_POOL]
                    .iter()
                    .copied()
                    .sum::<f32>()
                    / ATTN_POOL as f32;
                if (aout[t * ATTN_OUT_DIM + o_c] - pool).abs() > FP32_TOL {
                    attn_ok = false;
                }
            }
        }
        record_check(failures, attn_ok, "causal_attn_pool matches CPU reference");
    }

    /// Runs every MiniMax-H3 audio VAE check and returns the failure count.
    pub(super) fn run(gpu: *mut Gpu, slot: *mut MemorySlot) -> usize {
        let mut failures = 0usize;
        record_check(&mut failures, !gpu.is_null(), "gpu opened");
        test_conv1d(gpu, slot, &mut failures);
        test_conv_transpose1d(gpu, slot, &mut failures);
        test_activations(gpu, slot, &mut failures);
        test_helpers_and_causal_attn(gpu, slot, &mut failures);
        failures
    }
}

/// Video VAE 3D kernel checks ported from `tests/gpu/minimax_h3_video_vae.c`.
mod video_vae_test {
    use super::{
        OwnedBuf, copy_param, f16_to_f32, f32_to_f16, find_kernel, lcg_float, record_check,
        reflect_coord,
    };
    use eremite_core::gpu::{
        Gpu, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_run_kernel, gpu_select_kernel, gpu_sync,
    };
    use eremite_core::memory::MemorySlot;

    /// Latent channel count matching `minimax_h3_video_vae.metal`.
    const LATENT_CH: usize = 24;
    /// Hidden dimension of the 3D ViT decoder.
    const VVAE_DIM: usize = 2048;
    /// Attention head count of the 3D ViT decoder.
    const HEADS: usize = 32;
    /// Dimension per attention head.
    const HEAD_DIM: usize = 64;
    /// Packed Q, K, V parts per head.
    const QKV_PARTS: usize = 3;
    /// Total 3D rotary pairs per head (`8t + 8h + 8w`).
    const ROT_PAIRS: usize = 24;
    /// Rotary frequencies per spatiotemporal axis.
    const FREQ_PER_AXIS: usize = 8;
    /// Learned register suffix count.
    const REGISTERS: usize = 4;
    /// Total suffix tokens (`4` registers + `1` zero token).
    const SUFFIX: usize = REGISTERS + 1;
    /// Padded row/column tile size.
    const TILE_M: usize = 64;
    /// Query rows processed per attention threadgroup.
    const ATTN_GROUP_ROWS: u32 = 32;
    /// Threads per threadgroup for 32-head FlashAttention.
    const ATTN_THREADS: u32 = 2 * ATTN_GROUP_ROWS;
    /// Threads per threadgroup for 3D tile embedding.
    const EMBED_THREADS: u32 = 256;
    /// Threads per threadgroup for 3D head packing and RoPE.
    const HEADS_THREADS: u32 = 32;
    /// Threads per threadgroup for 3D GroupNorm + SiLU.
    const GN_THREADS: u32 = 256;
    /// X threads per threadgroup for 3D causal `im2col`.
    const IM2COL_TX: u32 = 32;
    /// Y threads per threadgroup for 3D causal `im2col`.
    const IM2COL_TY: u32 = 8;
    /// QK-Norm variance epsilon.
    const NORM_EPS: f32 = 1e-5;
    /// GroupNorm variance epsilon.
    const GN_EPS: f32 = 1e-6;
    /// Full circle angle `2 * pi` in radians.
    const TWO_PI: f32 = core::f32::consts::TAU;
    /// Voxel center offset matching normalized coordinates.
    const CELL_CENTER: f32 = 0.5;
    /// Maximum allowed absolute FP32 error.
    const FP32_TOL: f32 = 1e-4;
    /// Maximum allowed absolute FP16 error.
    const FP16_TOL: f32 = 2e-2;
    /// Rotary base frequency theta.
    const ROPE_THETA: f64 = 100.0;

    /// Parameters passed to `minimax_h3_vvae_embed`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VvaeEmbedParam {
        /// Latent tile frames.
        t_lat: u32,
        /// Latent tile height.
        h_lat: u32,
        /// Latent tile width.
        w_lat: u32,
    }

    /// Parameters passed to `minimax_h3_vvae_heads`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VvaeHeadsParam {
        /// Sequence length.
        rows: u32,
        /// Padded head stride.
        padded: u32,
        /// Latent tile frames.
        t_lat: u32,
        /// Latent tile height.
        h_lat: u32,
        /// Latent tile width.
        w_lat: u32,
        /// Per-head non-affine QK RMSNorm epsilon.
        eps: f32,
    }

    /// Parameters passed to `minimax_h3_vvae_attend`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VvaeAttendParam {
        /// Sequence length.
        rows: u32,
        /// Padded head stride.
        padded: u32,
    }

    /// Parameters passed to `minimax_h3_vvae_gn_silu_3d`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VvaeGn3dParam {
        /// Pixels per frame (`H * W`).
        hw: u32,
        /// Channel count.
        channels: u32,
        /// Group count.
        groups: u32,
        /// GroupNorm epsilon.
        eps: f32,
    }

    /// Parameters passed to `minimax_h3_vvae_im2col_3d_f16`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VvaeIm2Col3dParam {
        /// Input frame count.
        in_t: u32,
        /// Input height.
        in_h: u32,
        /// Input width.
        in_w: u32,
        /// Input channels.
        cin: u32,
        /// Output width.
        out_w: u32,
        /// Output frame index.
        ot: u32,
        /// Starting output row.
        out_y0: u32,
        /// Strip height in output rows.
        strip_h: u32,
        /// Temporal kernel width.
        kt: u32,
        /// Spatial kernel side length.
        ks: u32,
        /// Temporal stride.
        time_stride: u32,
        /// Spatial stride.
        space_stride: u32,
        /// Causal zero front padding in frames.
        front_pad: u32,
        /// Top reflect padding.
        pad_h: u32,
        /// Left reflect padding.
        pad_w: u32,
        /// Padded inner `K` width rounded to 64.
        k_padded: u32,
    }

    /// Tests 3D video VAE tile embedding (`post_quant_conv` + `x_embedder` + suffix tokens).
    fn test_vvae_embed(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_emb = find_kernel(gpu, c"minimax_h3_vvae_embed");
        let tl = 3usize;
        let hl = 6usize;
        let wl = 7usize;
        let patches = tl * hl * wl;
        let rows = patches + SUFFIX;
        let mut rng = 0x1111_2222_u32;

        let mut bz = OwnedBuf::alloc(gpu, slot, LATENT_CH * patches * 4);
        let mut bpw = OwnedBuf::alloc(gpu, slot, LATENT_CH * LATENT_CH * 4);
        let mut bpb = OwnedBuf::alloc(gpu, slot, LATENT_CH * 4);
        let mut bew = OwnedBuf::alloc(gpu, slot, VVAE_DIM * LATENT_CH * 4);
        let mut beb = OwnedBuf::alloc(gpu, slot, VVAE_DIM * 4);
        let mut breg = OwnedBuf::alloc(gpu, slot, REGISTERS * VVAE_DIM * 4);
        let bout = OwnedBuf::alloc(gpu, slot, rows * VVAE_DIM * 4);

        for v in bz.as_mut_slice::<f32>(LATENT_CH * patches) {
            *v = lcg_float(&mut rng);
        }
        for v in bpw.as_mut_slice::<f32>(LATENT_CH * LATENT_CH) {
            *v = lcg_float(&mut rng) * 0.25;
        }
        for v in bpb.as_mut_slice::<f32>(LATENT_CH) {
            *v = lcg_float(&mut rng);
        }
        for v in bew.as_mut_slice::<f32>(VVAE_DIM * LATENT_CH) {
            *v = lcg_float(&mut rng) * 0.25;
        }
        for v in beb.as_mut_slice::<f32>(VVAE_DIM) {
            *v = lcg_float(&mut rng);
        }
        for v in breg.as_mut_slice::<f32>(REGISTERS * VVAE_DIM) {
            *v = lcg_float(&mut rng);
        }

        let p = VvaeEmbedParam {
            t_lat: tl as u32,
            h_lat: hl as u32,
            w_lat: wl as u32,
        };
        // SAFETY: Bound buffers cover all 3D tile patches and suffixes through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_emb);
            gpu_bind_buffer(&raw mut cmd, 0, bz.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bpw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bpb.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, bew.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, beb.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, breg.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, bout.as_ptr(), 0);
            copy_param(&raw mut cmd, 7, &p);
            gpu_run_kernel(&raw mut cmd, rows as u32, 1, 1, EMBED_THREADS, 1, 1);
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let z = bz.as_slice::<f32>(LATENT_CH * patches);
        let pw = bpw.as_slice::<f32>(LATENT_CH * LATENT_CH);
        let pb = bpb.as_slice::<f32>(LATENT_CH);
        let ew = bew.as_slice::<f32>(VVAE_DIM * LATENT_CH);
        let eb = beb.as_slice::<f32>(VVAE_DIM);
        let reg = breg.as_slice::<f32>(REGISTERS * VVAE_DIM);
        let out = bout.as_slice::<f32>(rows * VVAE_DIM);
        let mut ok = true;
        for r in 0..rows {
            if r < patches {
                let mut zp = [0.0_f32; LATENT_CH];
                for (c, zpv) in zp.iter_mut().enumerate() {
                    let mut acc = pb[c];
                    for k in 0..LATENT_CH {
                        acc += pw[c * LATENT_CH + k] * z[k * patches + r];
                    }
                    *zpv = acc;
                }
                for c in 0..VVAE_DIM {
                    let mut acc = eb[c];
                    for (k, &zpv) in zp.iter().enumerate() {
                        acc += ew[c * LATENT_CH + k] * zpv;
                    }
                    if (out[r * VVAE_DIM + c] - acc).abs() > FP32_TOL {
                        ok = false;
                    }
                }
            } else if r - patches < REGISTERS {
                let rr = &reg[(r - patches) * VVAE_DIM..(r - patches + 1) * VVAE_DIM];
                let or = &out[r * VVAE_DIM..(r + 1) * VVAE_DIM];
                if or.iter().zip(rr.iter()).any(|(&a, &b)| a != b) {
                    ok = false;
                }
            } else if out[r * VVAE_DIM..(r + 1) * VVAE_DIM]
                .iter()
                .any(|&v| v != 0.0)
            {
                ok = false;
            }
        }
        record_check(failures, ok, "vvae_embed matches CPU reference");
    }

    /// Tests 32-head QK-Norm + 3D partial RoPE and 32-head bidirectional FlashAttention.
    fn test_vvae_heads_and_attend(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_heads = find_kernel(gpu, c"minimax_h3_vvae_heads");
        let k_attend = find_kernel(gpu, c"minimax_h3_vvae_attend");
        let tl = 3usize;
        let hl = 6usize;
        let wl = 7usize;
        let patches = tl * hl * wl;
        let rows = patches + SUFFIX;
        let padded = rows.div_ceil(TILE_M) * TILE_M;
        let mut rng = 0x2222_3333_u32;

        let mut bqkv = OwnedBuf::alloc(gpu, slot, rows * QKV_PARTS * VVAE_DIM * 4);
        let mut binv = OwnedBuf::alloc(gpu, slot, FREQ_PER_AXIS * 4);
        let bq = OwnedBuf::alloc(gpu, slot, HEADS * padded * HEAD_DIM * 2);
        let bk = OwnedBuf::alloc(gpu, slot, HEADS * padded * HEAD_DIM * 2);
        let bv = OwnedBuf::alloc(gpu, slot, HEADS * padded * HEAD_DIM * 2);
        let bo = OwnedBuf::alloc(gpu, slot, rows * VVAE_DIM * 4);

        for v in bqkv.as_mut_slice::<f32>(rows * QKV_PARTS * VVAE_DIM) {
            *v = lcg_float(&mut rng) * 0.5;
        }
        for (i, iv) in binv
            .as_mut_slice::<f32>(FREQ_PER_AXIS)
            .iter_mut()
            .enumerate()
        {
            *iv = (1.0 / ROPE_THETA.powf(i as f64 / FREQ_PER_AXIS as f64)) as f32;
        }

        let hp = VvaeHeadsParam {
            rows: rows as u32,
            padded: padded as u32,
            t_lat: tl as u32,
            h_lat: hl as u32,
            w_lat: wl as u32,
            eps: NORM_EPS,
        };
        let ap = VvaeAttendParam {
            rows: rows as u32,
            padded: padded as u32,
        };
        // SAFETY: Bound buffers cover padded 32-head FP16 layouts through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, bqkv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, binv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bq.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, bk.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, bv.as_ptr(), 0);
            copy_param(&raw mut cmd, 5, &hp);
            gpu_run_kernel(
                &raw mut cmd,
                (QKV_PARTS * HEADS) as u32,
                padded as u32,
                1,
                HEADS_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, bq.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bk.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, bo.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &ap);
            gpu_run_kernel(
                &raw mut cmd,
                (rows as u32).div_ceil(ATTN_GROUP_ROWS) * HEADS as u32,
                1,
                1,
                ATTN_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let qkv = bqkv.as_slice::<f32>(rows * QKV_PARTS * VVAE_DIM);
        let inv = binv.as_slice::<f32>(FREQ_PER_AXIS);
        let gq = bq.as_slice::<u16>(HEADS * padded * HEAD_DIM);
        let gk = bk.as_slice::<u16>(HEADS * padded * HEAD_DIM);
        let gv = bv.as_slice::<u16>(HEADS * padded * HEAD_DIM);

        let mut ref_q = vec![0.0_f32; HEADS * rows * HEAD_DIM];
        let mut ref_k = vec![0.0_f32; HEADS * rows * HEAD_DIM];
        let mut ref_v = vec![0.0_f32; HEADS * rows * HEAD_DIM];
        let mut heads_ok = true;
        let hw = hl * wl;
        for r in 0..rows {
            let coords = if r < patches {
                let pt = r / hw;
                let rem = r % hw;
                let py = rem / wl;
                let px = rem % wl;
                [
                    (pt as f32 + CELL_CENTER) / tl as f32 * 2.0 - 1.0,
                    (py as f32 + CELL_CENTER) / hl as f32 * 2.0 - 1.0,
                    (px as f32 + CELL_CENTER) / wl as f32 * 2.0 - 1.0,
                ]
            } else {
                [0.0, 0.0, 0.0]
            };
            for h in 0..HEADS {
                for kind in 0..QKV_PARTS {
                    let sbase = r * QKV_PARTS * VVAE_DIM + (h * QKV_PARTS + kind) * HEAD_DIM;
                    let mut vec_h = [0.0_f32; HEAD_DIM];
                    vec_h.copy_from_slice(&qkv[sbase..sbase + HEAD_DIM]);
                    if kind < 2 {
                        let ss: f32 = vec_h.iter().map(|&v| v * v).sum();
                        let inv_r = 1.0 / (ss / HEAD_DIM as f32 + NORM_EPS).sqrt();
                        for v in &mut vec_h {
                            *v *= inv_r;
                        }
                        if r < patches {
                            for i in 0..ROT_PAIRS {
                                let axis = i / FREQ_PER_AXIS;
                                let fi = i % FREQ_PER_AXIS;
                                let (sn, cs) = (TWO_PI * coords[axis] * inv[fi]).sin_cos();
                                let u0 = vec_h[i];
                                let u1 = vec_h[i + ROT_PAIRS];
                                vec_h[i] = u0 * cs - u1 * sn;
                                vec_h[i + ROT_PAIRS] = u1 * cs + u0 * sn;
                            }
                        }
                    }
                    let rbase = (h * rows + r) * HEAD_DIM;
                    let gbase = (h * padded + r) * HEAD_DIM;
                    let (rdst, gdst) = match kind {
                        0 => (
                            &mut ref_q[rbase..rbase + HEAD_DIM],
                            &gq[gbase..gbase + HEAD_DIM],
                        ),
                        1 => (
                            &mut ref_k[rbase..rbase + HEAD_DIM],
                            &gk[gbase..gbase + HEAD_DIM],
                        ),
                        _ => (
                            &mut ref_v[rbase..rbase + HEAD_DIM],
                            &gv[gbase..gbase + HEAD_DIM],
                        ),
                    };
                    for d in 0..HEAD_DIM {
                        rdst[d] = vec_h[d];
                        if (f16_to_f32(gdst[d]) - vec_h[d]).abs() > FP16_TOL {
                            heads_ok = false;
                        }
                    }
                }
            }
        }
        record_check(
            failures,
            heads_ok,
            "vvae_heads 32-head QK-Norm + 3D partial RoPE matches",
        );

        let got_o = bo.as_slice::<f32>(rows * VVAE_DIM);
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let mut attn_ok = true;
        let mut scores = vec![0.0_f32; rows];
        for h in 0..HEADS {
            for qr in 0..rows {
                let qrow = &ref_q[(h * rows + qr) * HEAD_DIM..(h * rows + qr + 1) * HEAD_DIM];
                let mut mx = f32::NEG_INFINITY;
                for (kr, sc) in scores.iter_mut().enumerate() {
                    let krow = &ref_k[(h * rows + kr) * HEAD_DIM..(h * rows + kr + 1) * HEAD_DIM];
                    let mut dot = 0.0_f32;
                    for (&qv, &kv) in qrow.iter().zip(krow.iter()) {
                        dot += qv * kv;
                    }
                    *sc = dot * scale;
                    if *sc > mx {
                        mx = *sc;
                    }
                }
                let mut lsum = 0.0_f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    lsum += *sc;
                }
                for d in 0..HEAD_DIM {
                    let mut acc = 0.0_f32;
                    for (kr, &sc) in scores.iter().enumerate() {
                        acc += sc * ref_v[(h * rows + kr) * HEAD_DIM + d];
                    }
                    let got = got_o[qr * VVAE_DIM + h * HEAD_DIM + d];
                    if (got - acc / lsum).abs() > FP16_TOL {
                        attn_ok = false;
                    }
                }
            }
        }
        record_check(
            failures,
            attn_ok,
            "vvae_attend 32-head FlashAttention matches CPU reference",
        );
    }

    /// Tests temporal-isolated 3D GroupNorm + SiLU and causal 3D FP16 `im2col`.
    fn test_vvae_encoder_3d(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_gn = find_kernel(gpu, c"minimax_h3_vvae_gn_silu_3d");
        let k_im = find_kernel(gpu, c"minimax_h3_vvae_im2col_3d_f16");
        let mut rng = 0x3333_4444_u32;

        let frames = 5usize;
        let h = 7usize;
        let w = 9usize;
        let hw = h * w;
        let ch = 64usize;
        let groups = 32usize;
        let gc = ch / groups;
        let mut bx = OwnedBuf::alloc(gpu, slot, frames * hw * ch * 4);
        let mut bw = OwnedBuf::alloc(gpu, slot, ch * 4);
        let mut bb = OwnedBuf::alloc(gpu, slot, ch * 4);
        let by = OwnedBuf::alloc(gpu, slot, frames * hw * ch * 4);
        for f in 0..frames {
            let fslice =
                &mut bx.as_mut_slice::<f32>(frames * hw * ch)[f * hw * ch..(f + 1) * hw * ch];
            for v in fslice {
                *v = lcg_float(&mut rng) + f as f32 * 2.0;
            }
        }
        for c in 0..ch {
            bw.as_mut_slice::<f32>(ch)[c] = 0.5 + lcg_float(&mut rng);
            bb.as_mut_slice::<f32>(ch)[c] = lcg_float(&mut rng);
        }

        let gp = VvaeGn3dParam {
            hw: hw as u32,
            channels: ch as u32,
            groups: groups as u32,
            eps: GN_EPS,
        };
        // SAFETY: Bound buffers cover `frames * hw * ch` and `ch` floats through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_gn);
            gpu_bind_buffer(&raw mut cmd, 0, bx.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, bw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, bb.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, by.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &gp);
            gpu_run_kernel(
                &raw mut cmd,
                groups as u32,
                frames as u32,
                1,
                GN_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let x = bx.as_slice::<f32>(frames * hw * ch);
        let gw = bw.as_slice::<f32>(ch);
        let gb = bb.as_slice::<f32>(ch);
        let y = by.as_slice::<f32>(frames * hw * ch);
        let mut gn_ok = true;
        let count = (hw * gc) as f32;
        for f in 0..frames {
            let xf = &x[f * hw * ch..(f + 1) * hw * ch];
            let yf = &y[f * hw * ch..(f + 1) * hw * ch];
            for g in 0..groups {
                let mut sum = 0.0_f32;
                for pix in 0..hw {
                    for c in g * gc..(g + 1) * gc {
                        sum += xf[pix * ch + c];
                    }
                }
                let mean = sum / count;
                let mut sq = 0.0_f32;
                for pix in 0..hw {
                    for c in g * gc..(g + 1) * gc {
                        let d = xf[pix * ch + c] - mean;
                        sq += d * d;
                    }
                }
                let inv = 1.0 / (sq / count + GN_EPS).sqrt();
                for pix in 0..hw {
                    for c in g * gc..(g + 1) * gc {
                        let v = gw[c] * ((xf[pix * ch + c] - mean) * inv) + gb[c];
                        let ref_val = v / (1.0 + (-v).exp());
                        if (yf[pix * ch + c] - ref_val).abs() > FP32_TOL {
                            gn_ok = false;
                        }
                    }
                }
            }
        }
        record_check(
            failures,
            gn_ok,
            "vvae_gn_silu_3d temporal-isolated GroupNorm + SiLU matches",
        );

        // Causal-zero temporal + reflect spatial 3D im2col (`s_t=2, s_s=2, front_pad=2`).
        let in_t = 5usize;
        let in_h = 6usize;
        let in_w = 8usize;
        let cin = 7usize;
        let out_h = in_h / 2;
        let out_w = in_w / 2;
        let k_raw = 3 * 3 * 3 * cin;
        let k_pad = k_raw.div_ceil(TILE_M) * TILE_M;
        let m_pad = (out_h * out_w).div_ceil(TILE_M) * TILE_M;
        let bim = OwnedBuf::alloc(gpu, slot, m_pad * k_pad * 2);

        let mut im_ok = true;
        for ot in 0..3usize {
            let ip = VvaeIm2Col3dParam {
                in_t: in_t as u32,
                in_h: in_h as u32,
                in_w: in_w as u32,
                cin: cin as u32,
                out_w: out_w as u32,
                ot: ot as u32,
                out_y0: 0,
                strip_h: out_h as u32,
                kt: 3,
                ks: 3,
                time_stride: 2,
                space_stride: 2,
                front_pad: 2,
                pad_h: 0,
                pad_w: 0,
                k_padded: k_pad as u32,
            };
            // SAFETY: Reused `bx` holds `20160` floats, exceeding `in_t * in_h * in_w * cin = 1680`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_im);
                gpu_bind_buffer(&raw mut cmd, 0, bx.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, bim.as_ptr(), 0);
                copy_param(&raw mut cmd, 2, &ip);
                gpu_run_kernel(
                    &raw mut cmd,
                    (k_pad as u32).div_ceil(IM2COL_TX),
                    (m_pad as u32).div_ceil(IM2COL_TY),
                    1,
                    IM2COL_TX,
                    IM2COL_TY,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }
            let im = bim.as_slice::<u16>(m_pad * k_pad);
            for row in 0..m_pad {
                for col in 0..k_pad {
                    let mut want = f32_to_f16(0.0);
                    if row < out_h * out_w && col < k_raw {
                        let oy = row / out_w;
                        let ox = row % out_w;
                        let tap = col / cin;
                        let c = col % cin;
                        let tk = tap / 9;
                        let st = tap % 9;
                        let ky = st / 3;
                        let kx = st % 3;
                        let it = (ot * 2 + tk) as isize - 2;
                        if (0..in_t as isize).contains(&it) {
                            let iy = reflect_coord((oy * 2 + ky) as isize, in_h);
                            let ix = reflect_coord((ox * 2 + kx) as isize, in_w);
                            want = f32_to_f16(x[((it as usize * in_h + iy) * in_w + ix) * cin + c]);
                        }
                    }
                    if f16_to_f32(im[row * k_pad + col]) != f16_to_f32(want) {
                        im_ok = false;
                    }
                }
            }
        }
        record_check(
            failures,
            im_ok,
            "vvae_im2col_3d_f16 causal temporal + reflect spatial matches",
        );
    }

    /// Runs every MiniMax-H3 video VAE check and returns the failure count.
    pub(super) fn run(gpu: *mut Gpu, slot: *mut MemorySlot) -> usize {
        let mut failures = 0usize;
        record_check(&mut failures, !gpu.is_null(), "gpu opened");
        test_vvae_embed(gpu, slot, &mut failures);
        test_vvae_heads_and_attend(gpu, slot, &mut failures);
        test_vvae_encoder_3d(gpu, slot, &mut failures);
        failures
    }
}

/// Runs MiniMax-H3 image VAE spatial tiling and 2D Metal GPU kernel checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_minimax_h3_vae() {
    let memory = memory_new();
    // SAFETY: `memory` is a live controller returned by `memory_new`.
    let slot = unsafe { memory_shared(memory) };
    let gpu = open_gpu();
    let failures = image_vae_test::run(gpu, slot);
    // SAFETY: All GPU buffers have dropped; drain deferred frees and release `memory`.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_free(memory);
    }
    assert_eq!(failures, 0, "minimax_h3_vae: {failures} check(s) failed");
}

/// Runs MiniMax-H3 stereo audio VAE Metal GPU kernel checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_minimax_h3_audio_vae() {
    let mem = memory_new();
    // SAFETY: `mem` is a live controller returned by `memory_new`.
    let slot = unsafe { memory_shared(mem) };
    let gpu = open_gpu();
    let failures = audio_vae_test::run(gpu, slot);
    // SAFETY: All GPU buffers have dropped; drain deferred frees and release `mem`.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_free(mem);
    }
    assert_eq!(
        failures, 0,
        "minimax_h3_audio_vae: {failures} check(s) failed"
    );
}

/// Runs MiniMax-H3 causal 3D video VAE Metal GPU kernel checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_minimax_h3_video_vae() {
    let mem = memory_new();
    // SAFETY: `mem` is a live controller returned by `memory_new`.
    let slot = unsafe { memory_shared(mem) };
    let gpu = open_gpu();
    let failures = video_vae_test::run(gpu, slot);
    // SAFETY: All GPU buffers have dropped; drain deferred frees and release `mem`.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_free(mem);
    }
    assert_eq!(
        failures, 0,
        "minimax_h3_video_vae: {failures} check(s) failed"
    );
}
