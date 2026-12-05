//! Metal GPU integration tests for MiniMax-H3 DiT and TokenRefiner kernels.

use core::ffi::{CStr, c_int, c_void};
use core::ptr;
use eremite_core::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_alloc, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes,
    gpu_find_kernel, gpu_free, gpu_new, gpu_return_freed_memory, gpu_run_kernel, gpu_select_kernel,
    gpu_sync,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{MemorySlot, memory_free, memory_new, memory_shared};

/// DiT attention head count matching `minimax_h3_dit.metal`.
const DIT_HEADS: usize = 56;
/// Dimension per DiT attention head.
const DIT_HEAD_DIM: usize = 128;
/// Total DiT attention inner width (`56 * 128`).
const DIT_INNER: usize = DIT_HEADS * DIT_HEAD_DIM;
/// Combined fused QKV projection width (`3 * DIT_INNER`).
const DIT_QKV_WIDTH: usize = 3 * DIT_INNER;
/// Total partial 3D rotary pairs per head (`48` pairs = `96` of `128` dims).
const DIT_ROT_PAIRS: usize = 48;
/// Rotary frequencies per 3D spatial/temporal axis.
const DIT_ROPE_FREQS: usize = 16;
/// Low-rank timestep AdaLN rank.
const DIT_ADALN_RANK: usize = 8;

/// Row tile height for BF16 matrix and attention kernels.
const TILE_M: usize = 64;
/// Row tile height for INT8 ConvRot activation buffers.
const TILE_M_I8: usize = 128;
/// Column tile width for BF16 matrix kernels.
const TILE_N: usize = 64;
/// Threads per threadgroup for BF16 matrix and attention kernels.
const MM_THREADS: u32 = 128;
/// Row tile height for `minimax_h3_mm_f32`.
const F32MM_TILE_M: usize = 64;
/// Column tile width for `minimax_h3_mm_f32`.
const F32MM_TILE_N: usize = 32;
/// Threads per threadgroup for `minimax_h3_mm_f32`.
const F32MM_THREADS: u32 = 128;
/// Threads per threadgroup for ConvRot quantization kernels.
const CONVROT_THREADS: u32 = 256;
/// Threads per threadgroup for RMSNorm modulation kernels.
const NORM_THREADS: u32 = 256;
/// Threads per threadgroup for QKV head splitting and RoPE.
const HEADS_THREADS: u32 = 64;
/// Threads per threadgroup for 1D elementwise AdaLN kernels.
const ELEM_THREADS: u32 = 256;
/// Threads per threadgroup for 2D packing and gate-add kernels.
const GRID2D_THREADS: u32 = 32;

/// RMSNorm variance epsilon.
const NORM_EPS: f32 = 1e-5;
/// Maximum allowed absolute FP32 error.
const FP32_TOL: f32 = 1e-4;
/// Maximum allowed absolute BF16 error.
const BF16_TOL: f32 = 5e-2;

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
/// Smallest shifted exponent that can round to a non-zero `f16` subnormal.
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

/// Parameters passed to `minimax_h3_x_bf16`.
#[repr(C)]
#[allow(dead_code)]
struct Bf16XParam {
    /// Active row count.
    m: u32,
    /// Inner width in elements.
    k: u32,
    /// Input row stride in elements.
    lda: u32,
    /// Non-zero when `pre_quant_scale` is applied.
    has_scale: u32,
}

/// Parameters passed to `minimax_h3_mm_bf16`.
#[repr(C)]
#[allow(dead_code)]
struct Bf16MMParam {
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

/// Parameters passed to `minimax_h3_mm_f32`.
#[repr(C)]
#[allow(dead_code)]
struct F32MMParam {
    /// Active row count.
    m: u32,
    /// Output width in columns.
    n: u32,
    /// Inner width in elements.
    k: u32,
    /// Output row stride in elements.
    ldy: u32,
}

/// Parameters passed to `minimax_h3_dit_adaln`.
#[repr(C)]
#[allow(dead_code)]
struct DitAdalnParam {
    /// Number of timesteps.
    num_t: u32,
    /// Output width per timestep.
    out_dim: u32,
    /// Non-zero when bias uses FP16 instead of BF16.
    bias_f16: u32,
}

/// Parameters passed to `minimax_h3_dit_norm_mod`.
#[repr(C)]
#[allow(dead_code)]
struct DitNormModParam {
    /// Row width in floats.
    dim: u32,
    /// Modulation table row stride in floats.
    mod_stride: u32,
    /// Shift vector offset inside a modulation row.
    shift_off: u32,
    /// Scale vector offset inside a modulation row.
    scale_off: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_dit_norm_mod_convrot`.
#[repr(C)]
#[allow(dead_code)]
struct DitNormModConvRotParam {
    /// Active row count.
    m: u32,
    /// Row width in floats.
    dim: u32,
    /// Modulation table row stride in floats.
    mod_stride: u32,
    /// Shift vector offset inside a modulation row.
    shift_off: u32,
    /// Scale vector offset inside a modulation row.
    scale_off: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_convrot_quant_i8`.
#[repr(C)]
#[allow(dead_code)]
struct ConvRotParam {
    /// Active row count.
    m: u32,
    /// Inner width in floats.
    k: u32,
    /// Input row stride in floats.
    lda: u32,
}

/// Parameters passed to `minimax_h3_dit_gate_add`.
#[repr(C)]
#[allow(dead_code)]
struct DitGateAddParam {
    /// Active row count.
    rows: u32,
    /// Row width in floats.
    dim: u32,
    /// Modulation table row stride in floats.
    mod_stride: u32,
    /// Gate vector offset inside a modulation row.
    gate_off: u32,
}

/// Parameters passed to `minimax_h3_dit_heads`.
#[repr(C)]
#[allow(dead_code)]
struct DitHeadsParam {
    /// Active sequence length.
    rows: u32,
    /// Padded head sequence stride.
    padded: u32,
    /// Non-zero to enable partial 3D split-half RoPE.
    use_rope: u32,
    /// Per-head affine QK RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_dit_attend`.
#[repr(C)]
#[allow(dead_code)]
struct DitAttendParam {
    /// Active sequence length.
    rows: u32,
    /// Padded head sequence stride.
    padded: u32,
    /// Starting 64-row query tile index.
    tile_offset: u32,
    /// Number of query tiles processed by this dispatch.
    slice_tiles: u32,
}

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

    /// Returns a pointer to the underlying Metal buffer descriptor.
    fn as_ptr(&self) -> *const Buf {
        &raw const self.raw
    }

    /// Fills the mapped allocation with `value`.
    fn fill_bytes(&mut self, value: u8) {
        // SAFETY: Exclusive borrow of mapped unified-memory allocation.
        unsafe { ptr::write_bytes(self.raw.ptr, value, self.raw.size) };
    }

    /// Returns a shared typed slice of `len` elements at byte offset 0.
    fn as_slice<T>(&self, len: usize) -> &[T] {
        assert!(len * core::mem::size_of::<T>() <= self.raw.size);
        // SAFETY: Page-aligned unified memory sized for `len` items of `T`.
        unsafe { core::slice::from_raw_parts(self.raw.ptr.cast::<T>(), len) }
    }

    /// Returns a mutable typed slice of `len` elements at byte offset 0.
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
            // SAFETY: Releases the allocation once while its `MemorySlot` is live.
            unsafe { gpu_free(&raw mut self.raw) };
        }
    }
}

/// Resolves a compiled Metal kernel by NUL-terminated name.
fn find_kernel(gpu: *mut Gpu, name: &CStr) -> c_int {
    // SAFETY: `gpu` is live and `name` is NUL-terminated.
    unsafe { gpu_find_kernel(gpu, name.as_ptr()) }
}

/// Copies a typed `#[repr(C)]` parameter value inline to argument index `idx`.
fn copy_param<T>(cmd: *mut GpuCommandBuffer, idx: c_int, param: &T) {
    // SAFETY: Caller supplies an active command buffer and initialized `param`.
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

/// Advances a 32-bit xorshift state and returns the next word.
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

/// Rounds FP32 to BF16 using round-to-nearest ties-to-even.
fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Converts a raw BF16 bit pattern to FP32.
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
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

/// Tests `minimax_h3_mm_bf16` with and without bias across tile boundaries.
fn test_mm_bf16(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
    let k_x = find_kernel(gpu, c"minimax_h3_x_bf16");
    let k_mm = find_kernel(gpu, c"minimax_h3_mm_bf16");
    let ms = [17usize, 65];
    let k = 128usize;
    let n = 128usize;
    let mut rng = 0x1029_3847_u32;

    let mut worst = 0.0_f32;
    for m in ms {
        let padded = m.div_ceil(TILE_M) * TILE_M;
        for has_bias in [false, true] {
            let mut x = OwnedBuf::alloc(gpu, slot, m * k * 4);
            let dummy = OwnedBuf::alloc(gpu, slot, 16);
            let xb = OwnedBuf::alloc(gpu, slot, padded * k * 2);
            let mut w = OwnedBuf::alloc(gpu, slot, n * k * 2);
            let mut b = OwnedBuf::alloc(gpu, slot, n * 4);
            let y = OwnedBuf::alloc(gpu, slot, m * n * 4);

            for v in x.as_mut_slice::<f32>(m * k) {
                *v = 0.5 * rng_float(&mut rng);
            }
            for v in w.as_mut_slice::<u16>(n * k) {
                *v = f32_to_bf16(0.5 * rng_float(&mut rng));
            }
            for v in b.as_mut_slice::<f32>(n) {
                *v = rng_float(&mut rng);
            }

            let xp_arg = Bf16XParam {
                m: m as u32,
                k: k as u32,
                lda: k as u32,
                has_scale: 0,
            };
            let mp_arg = Bf16MMParam {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                ldy: n as u32,
                has_bias: u32::from(has_bias),
            };
            // SAFETY: Bound buffers cover padded BF16 matrix tiles through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_x);
                gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, dummy.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, xb.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &xp_arg);
                gpu_run_kernel(
                    &raw mut cmd,
                    ((k / 4) as u32).div_ceil(GRID2D_THREADS),
                    padded as u32,
                    1,
                    GRID2D_THREADS,
                    1,
                    1,
                );

                gpu_select_kernel(&raw mut cmd, k_mm);
                gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, xb.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, b.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, y.as_ptr(), 0);
                copy_param(&raw mut cmd, 4, &mp_arg);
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

            let xp = x.as_slice::<f32>(m * k);
            let wp = w.as_slice::<u16>(n * k);
            let bp = b.as_slice::<f32>(n);
            let yp = y.as_slice::<f32>(m * n);
            for r in 0..m {
                let xr = &xp[r * k..(r + 1) * k];
                for c in 0..n {
                    let wc = &wp[c * k..(c + 1) * k];
                    let mut ref_val = if has_bias { bp[c] } else { 0.0 };
                    for (&xv, &wv) in xr.iter().zip(wc.iter()) {
                        ref_val += bf16_to_f32(f32_to_bf16(xv)) * bf16_to_f32(wv);
                    }
                    worst = worst.max((yp[r * n + c] - ref_val).abs());
                }
            }
        }
    }
    record_check(
        failures,
        worst < BF16_TOL,
        "minimax_h3_mm_bf16 matches CPU reference with and without bias",
    );
}

/// Tests `minimax_h3_mm_f32` across tiled and odd shapes with NaN guard tails.
fn test_mm_f32(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
    let k_mm = find_kernel(gpu, c"minimax_h3_mm_f32");
    let shapes = [
        (17usize, 96usize, 128usize),
        (11, 128, 96),
        (1, 32, 32),
        (65, 32, 96),
        (73, 19, 37),
    ];
    let mut rng = 0x55AA_1234_u32;
    let mut worst = 0.0_f32;
    let mut all_finite = true;

    for (m, k, n) in shapes {
        let guard = 64 * k;
        let mut w = OwnedBuf::alloc(gpu, slot, (n * k + guard) * 4);
        let mut x = OwnedBuf::alloc(gpu, slot, (m * k + guard) * 4);
        let mut b = OwnedBuf::alloc(gpu, slot, n * 4);
        let y = OwnedBuf::alloc(gpu, slot, m * n * 4);

        let w_mut = w.as_mut_slice::<f32>(n * k + guard);
        for v in &mut w_mut[..n * k] {
            *v = 0.5 * rng_float(&mut rng);
        }
        w_mut[n * k..].fill(f32::NAN);

        let x_mut = x.as_mut_slice::<f32>(m * k + guard);
        for v in &mut x_mut[..m * k] {
            *v = 0.5 * rng_float(&mut rng);
        }
        x_mut[m * k..].fill(f32::NAN);

        for v in b.as_mut_slice::<f32>(n) {
            *v = rng_float(&mut rng);
        }

        let p = F32MMParam {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            ldy: n as u32,
        };
        // SAFETY: `w` and `x` include NaN guard tails past active bounds; buffers live past sync.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_mm);
            gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, x.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, b.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, y.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &p);
            gpu_run_kernel(
                &raw mut cmd,
                n.div_ceil(F32MM_TILE_N) as u32,
                m.div_ceil(F32MM_TILE_M) as u32,
                1,
                F32MM_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let wp = w.as_slice::<f32>(n * k);
        let xp = x.as_slice::<f32>(m * k);
        let bp = b.as_slice::<f32>(n);
        let yp = y.as_slice::<f32>(m * n);
        for r in 0..m {
            let xr = &xp[r * k..(r + 1) * k];
            for c in 0..n {
                let wc = &wp[c * k..(c + 1) * k];
                let mut ref_val = bp[c];
                for (&xv, &wv) in xr.iter().zip(wc.iter()) {
                    ref_val += xv * wv;
                }
                let got = yp[r * n + c];
                if !got.is_finite() {
                    all_finite = false;
                }
                worst = worst.max((got - ref_val).abs());
            }
        }
    }
    record_check(
        failures,
        all_finite && worst < FP32_TOL,
        "minimax_h3_mm_f32 matches CPU reference across tiled and odd shapes",
    );
}

/// Tests `minimax_h3_dit_adaln` with FP16 weights and both BF16 and FP16 biases.
fn test_adaln(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
    let k_adaln = find_kernel(gpu, c"minimax_h3_dit_adaln");
    let num_t = 2usize;
    let out_dim = 384usize;
    let mut rng = 0xABCD_EF01_u32;

    let mut w = OwnedBuf::alloc(gpu, slot, out_dim * DIT_ADALN_RANK * 2);
    let mut b = OwnedBuf::alloc(gpu, slot, out_dim * 2);
    let mut t_emb = OwnedBuf::alloc(gpu, slot, num_t * DIT_ADALN_RANK * 4);
    let out = OwnedBuf::alloc(gpu, slot, num_t * out_dim * 4);

    for v in w.as_mut_slice::<u16>(out_dim * DIT_ADALN_RANK) {
        *v = f32_to_f16(rng_float(&mut rng));
    }
    for v in t_emb.as_mut_slice::<f32>(num_t * DIT_ADALN_RANK) {
        *v = rng_float(&mut rng);
    }
    let wp = w.as_slice::<u16>(out_dim * DIT_ADALN_RANK);
    let tp = t_emb.as_slice::<f32>(num_t * DIT_ADALN_RANK);

    for bias_f16 in [false, true] {
        for bv in b.as_mut_slice::<u16>(out_dim) {
            let v = rng_float(&mut rng);
            *bv = if bias_f16 {
                f32_to_f16(v)
            } else {
                f32_to_bf16(v)
            };
        }
        let p = DitAdalnParam {
            num_t: num_t as u32,
            out_dim: out_dim as u32,
            bias_f16: u32::from(bias_f16),
        };
        // SAFETY: Bound buffers cover `num_t * out_dim` outputs through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_adaln);
            gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, b.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, t_emb.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, out.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &p);
            gpu_run_kernel(
                &raw mut cmd,
                (out_dim as u32).div_ceil(ELEM_THREADS),
                num_t as u32,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let bp = b.as_slice::<u16>(out_dim);
        let op = out.as_slice::<f32>(num_t * out_dim);
        let mut worst = 0.0_f32;
        for t in 0..num_t {
            for j in 0..out_dim {
                let mut ref_val = if bias_f16 {
                    f16_to_f32(bp[j])
                } else {
                    bf16_to_f32(bp[j])
                };
                for k in 0..DIT_ADALN_RANK {
                    ref_val += f16_to_f32(wp[j * DIT_ADALN_RANK + k]) * tp[t * DIT_ADALN_RANK + k];
                }
                worst = worst.max((op[t * out_dim + j] - ref_val).abs());
            }
        }
        let label = if bias_f16 {
            "minimax_h3_dit_adaln (F16 bias) matches CPU reference"
        } else {
            "minimax_h3_dit_adaln (BF16 bias) matches CPU reference"
        };
        record_check(failures, worst < FP32_TOL, label);
    }
}

/// Tests `minimax_h3_dit_norm_mod` and `minimax_h3_dit_gate_add` with per-token modality rows.
fn test_norm_mod_and_gate_add(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
    let k_nm = find_kernel(gpu, c"minimax_h3_dit_norm_mod");
    let k_ga = find_kernel(gpu, c"minimax_h3_dit_gate_add");
    let rows = 13usize;
    let dim = 128usize;
    let num_mod_rows = 4usize;
    let mod_stride = 6 * dim;
    let shift_off = 3 * dim;
    let scale_off = 4 * dim;
    let gate_off = 5 * dim;
    let mut rng = 0x7711_2233_u32;

    let mut x = OwnedBuf::alloc(gpu, slot, rows * dim * 4);
    let mut w = OwnedBuf::alloc(gpu, slot, dim * 4);
    let mut mod_buf = OwnedBuf::alloc(gpu, slot, num_mod_rows * mod_stride * 4);
    let mut mod_rows = OwnedBuf::alloc(gpu, slot, rows * 4);
    let y = OwnedBuf::alloc(gpu, slot, rows * dim * 4);

    let mut x_orig = vec![0.0_f32; rows * dim];
    for (xo, xg) in x_orig
        .iter_mut()
        .zip(x.as_mut_slice::<f32>(rows * dim).iter_mut())
    {
        let v = rng_float(&mut rng);
        *xo = v;
        *xg = v;
    }
    for v in w.as_mut_slice::<f32>(dim) {
        *v = 0.5 + rng_float(&mut rng);
    }
    for v in mod_buf.as_mut_slice::<f32>(num_mod_rows * mod_stride) {
        *v = 0.4 * rng_float(&mut rng);
    }
    for (r, mr) in mod_rows.as_mut_slice::<u32>(rows).iter_mut().enumerate() {
        *mr = (r % num_mod_rows) as u32;
    }

    let nmp = DitNormModParam {
        dim: dim as u32,
        mod_stride: mod_stride as u32,
        shift_off: shift_off as u32,
        scale_off: scale_off as u32,
        eps: NORM_EPS,
    };
    let gap = DitGateAddParam {
        rows: rows as u32,
        dim: dim as u32,
        mod_stride: mod_stride as u32,
        gate_off: gate_off as u32,
    };
    // SAFETY: All `mod_rows` entries lie in `0..num_mod_rows` and buffers live past `gpu_sync`.
    unsafe {
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, k_nm);
        gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, w.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, mod_buf.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, mod_rows.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, y.as_ptr(), 0);
        copy_param(&raw mut cmd, 5, &nmp);
        gpu_run_kernel(&raw mut cmd, rows as u32, 1, 1, NORM_THREADS, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_ga);
        gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, y.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, mod_buf.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, mod_rows.as_ptr(), 0);
        copy_param(&raw mut cmd, 4, &gap);
        gpu_run_kernel(
            &raw mut cmd,
            (dim as u32).div_ceil(GRID2D_THREADS),
            rows as u32,
            1,
            GRID2D_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);
    }

    let xp = x.as_slice::<f32>(rows * dim);
    let wp = w.as_slice::<f32>(dim);
    let mp = mod_buf.as_slice::<f32>(num_mod_rows * mod_stride);
    let mrp = mod_rows.as_slice::<u32>(rows);
    let yp = y.as_slice::<f32>(rows * dim);
    let mut worst_nm = 0.0_f32;
    let mut worst_ga = 0.0_f32;
    for r in 0..rows {
        let xr = &x_orig[r * dim..(r + 1) * dim];
        let ss: f32 = xr.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / dim as f32 + NORM_EPS).sqrt();
        let mr = mrp[r] as usize;
        for c in 0..dim {
            let shift = mp[mr * mod_stride + shift_off + c];
            let scale = mp[mr * mod_stride + scale_off + c];
            let gate = mp[mr * mod_stride + gate_off + c];
            let ref_y = (wp[c] * xr[c] * inv) * (1.0 + scale) + shift;
            let ref_x = xr[c] + gate * ref_y;
            worst_nm = worst_nm.max((yp[r * dim + c] - ref_y).abs());
            worst_ga = worst_ga.max((xp[r * dim + c] - ref_x).abs());
        }
    }
    record_check(
        failures,
        worst_nm < FP32_TOL,
        "minimax_h3_dit_norm_mod matches CPU reference",
    );
    record_check(
        failures,
        worst_ga < FP32_TOL,
        "minimax_h3_dit_gate_add matches CPU reference",
    );
}

/// Tests fused `minimax_h3_dit_norm_mod_convrot` across 1-pass and 2-pass widths.
fn test_norm_mod_convrot(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
    let k_nm = find_kernel(gpu, c"minimax_h3_dit_norm_mod");
    let k_rot = find_kernel(gpu, c"minimax_h3_convrot_quant_i8");
    let k_fused = find_kernel(gpu, c"minimax_h3_dit_norm_mod_convrot");
    let dims = [512usize, 16_640];
    let rows = 7usize;
    let num_mod_rows = 3usize;
    let padded = rows.div_ceil(TILE_M_I8) * TILE_M_I8;
    let mut rng = 0x4242_7788_u32;
    let mut ok = true;

    for dim in dims {
        let mod_stride = 6 * dim;
        let shift_off = 3 * dim;
        let scale_off = 4 * dim;
        let mut x = OwnedBuf::alloc(gpu, slot, rows * dim * 4);
        let mut w = OwnedBuf::alloc(gpu, slot, dim * 4);
        let mut mod_buf = OwnedBuf::alloc(gpu, slot, num_mod_rows * mod_stride * 4);
        let mut mod_rows = OwnedBuf::alloc(gpu, slot, rows * 4);
        let y = OwnedBuf::alloc(gpu, slot, rows * dim * 4);
        let mut xq_ref = OwnedBuf::alloc(gpu, slot, padded * dim);
        let xs_ref = OwnedBuf::alloc(gpu, slot, rows * 4);
        let mut xq_got = OwnedBuf::alloc(gpu, slot, padded * dim);
        let xs_got = OwnedBuf::alloc(gpu, slot, rows * 4);

        for v in x.as_mut_slice::<f32>(rows * dim) {
            *v = rng_float(&mut rng);
        }
        for v in w.as_mut_slice::<f32>(dim) {
            *v = 0.5 + rng_float(&mut rng);
        }
        for v in mod_buf.as_mut_slice::<f32>(num_mod_rows * mod_stride) {
            *v = 0.4 * rng_float(&mut rng);
        }
        for (r, mr) in mod_rows.as_mut_slice::<u32>(rows).iter_mut().enumerate() {
            *mr = (r % num_mod_rows) as u32;
        }
        xq_ref.fill_bytes(0x5A);
        xq_got.fill_bytes(0x5A);

        let nmp = DitNormModParam {
            dim: dim as u32,
            mod_stride: mod_stride as u32,
            shift_off: shift_off as u32,
            scale_off: scale_off as u32,
            eps: NORM_EPS,
        };
        let rp = ConvRotParam {
            m: rows as u32,
            k: dim as u32,
            lda: dim as u32,
        };
        let fp = DitNormModConvRotParam {
            m: rows as u32,
            dim: dim as u32,
            mod_stride: mod_stride as u32,
            shift_off: shift_off as u32,
            scale_off: scale_off as u32,
            eps: NORM_EPS,
        };
        // SAFETY: Bound buffers cover both unfused and fused ConvRot dispatches through sync.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_nm);
            gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, w.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, mod_buf.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, mod_rows.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, y.as_ptr(), 0);
            copy_param(&raw mut cmd, 5, &nmp);
            gpu_run_kernel(&raw mut cmd, rows as u32, 1, 1, NORM_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_rot);
            gpu_bind_buffer(&raw mut cmd, 0, y.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, xq_ref.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, xs_ref.as_ptr(), 0);
            copy_param(&raw mut cmd, 3, &rp);
            gpu_run_kernel(&raw mut cmd, padded as u32, 1, 1, CONVROT_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_fused);
            gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, w.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, mod_buf.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, mod_rows.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, xq_got.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, xs_got.as_ptr(), 0);
            copy_param(&raw mut cmd, 6, &fp);
            gpu_run_kernel(&raw mut cmd, padded as u32, 1, 1, CONVROT_THREADS, 1, 1);
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let qr = xq_ref.as_slice::<i8>(padded * dim);
        let qg = xq_got.as_slice::<i8>(padded * dim);
        let sr = xs_ref.as_slice::<f32>(rows);
        let sg = xs_got.as_slice::<f32>(rows);
        for r in 0..rows {
            if (sr[r] - sg[r]).abs() > 1e-7_f32.max(sr[r] * 1e-5) {
                ok = false;
            }
            for (&rv, &gv) in qr[r * dim..(r + 1) * dim]
                .iter()
                .zip(qg[r * dim..(r + 1) * dim].iter())
            {
                if (i32::from(rv) - i32::from(gv)).abs() > 1 {
                    ok = false;
                }
            }
        }
        if qg[rows * dim..padded * dim].iter().any(|&v| v != 0) {
            ok = false;
        }
    }
    record_check(
        failures,
        ok,
        "minimax_h3_dit_norm_mod_convrot matches unfused norm_mod + ConvRot across 1-pass and 2-pass widths",
    );
}

/// Tests `minimax_h3_dit_heads` with and without partial 3D split-half RoPE.
fn test_heads(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
    let k_heads = find_kernel(gpu, c"minimax_h3_dit_heads");
    let rows = 9usize;
    let padded = TILE_M;
    let mut rng = 0x3344_5566_u32;

    let head_elems = DIT_HEADS * padded * DIT_HEAD_DIM;
    let mut qkv = OwnedBuf::alloc(gpu, slot, rows * DIT_QKV_WIDTH * 4);
    let mut qn = OwnedBuf::alloc(gpu, slot, DIT_HEAD_DIM * 4);
    let mut kn = OwnedBuf::alloc(gpu, slot, DIT_HEAD_DIM * 4);
    let mut pos = OwnedBuf::alloc(gpu, slot, rows * 3 * 4);
    let mut inv = OwnedBuf::alloc(gpu, slot, DIT_ROPE_FREQS * 4);
    let qh = OwnedBuf::alloc(gpu, slot, head_elems * 2);
    let kh = OwnedBuf::alloc(gpu, slot, head_elems * 2);
    let vh = OwnedBuf::alloc(gpu, slot, head_elems * 2);

    for v in qkv.as_mut_slice::<f32>(rows * DIT_QKV_WIDTH) {
        *v = rng_float(&mut rng);
    }
    for i in 0..DIT_HEAD_DIM {
        qn.as_mut_slice::<f32>(DIT_HEAD_DIM)[i] = 0.5 + 0.5 * rng_float(&mut rng);
        kn.as_mut_slice::<f32>(DIT_HEAD_DIM)[i] = 0.5 + 0.5 * rng_float(&mut rng);
    }
    for v in pos.as_mut_slice::<f32>(rows * 3) {
        *v = 4.0 * rng_float(&mut rng);
    }
    for (i, iv) in inv
        .as_mut_slice::<f32>(DIT_ROPE_FREQS)
        .iter_mut()
        .enumerate()
    {
        *iv = 10_000.0_f32.powf(-(i as f32) / DIT_ROPE_FREQS as f32);
    }

    let qkvp = qkv.as_slice::<f32>(rows * DIT_QKV_WIDTH);
    let qnp = qn.as_slice::<f32>(DIT_HEAD_DIM);
    let knp = kn.as_slice::<f32>(DIT_HEAD_DIM);
    let posp = pos.as_slice::<f32>(rows * 3);
    let invp = inv.as_slice::<f32>(DIT_ROPE_FREQS);

    for use_rope in [false, true] {
        let p = DitHeadsParam {
            rows: rows as u32,
            padded: padded as u32,
            use_rope: u32::from(use_rope),
            eps: NORM_EPS,
        };
        // SAFETY: Bound buffers cover all 56 padded BF16 head arrays through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, qkv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, qn.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, kn.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, pos.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, inv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, qh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, kh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 7, vh.as_ptr(), 0);
            copy_param(&raw mut cmd, 8, &p);
            gpu_run_kernel(
                &raw mut cmd,
                (3 * DIT_HEADS) as u32,
                padded as u32,
                1,
                HEADS_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let qhp = qh.as_slice::<u16>(head_elems);
        let khp = kh.as_slice::<u16>(head_elems);
        let vhp = vh.as_slice::<u16>(head_elems);
        let mut worst = 0.0_f32;
        let mut pad_zero_ok = true;
        for h in 0..DIT_HEADS {
            for r in 0..padded {
                let base = (h * padded + r) * DIT_HEAD_DIM;
                if r >= rows {
                    for d in 0..DIT_HEAD_DIM {
                        pad_zero_ok &=
                            qhp[base + d] == 0 && khp[base + d] == 0 && vhp[base + d] == 0;
                    }
                    continue;
                }
                let vs = &qkvp[r * DIT_QKV_WIDTH + 2 * DIT_INNER + h * DIT_HEAD_DIM
                    ..r * DIT_QKV_WIDTH + 2 * DIT_INNER + (h + 1) * DIT_HEAD_DIM];
                for (d, &vval) in vs.iter().enumerate() {
                    worst = worst.max((bf16_to_f32(vhp[base + d]) - vval).abs());
                }
                for kind in 0..2 {
                    let src = &qkvp[r * DIT_QKV_WIDTH + kind * DIT_INNER + h * DIT_HEAD_DIM
                        ..r * DIT_QKV_WIDTH + kind * DIT_INNER + (h + 1) * DIT_HEAD_DIM];
                    let nw = if kind == 0 { qnp } else { knp };
                    let got = if kind == 0 {
                        &qhp[base..base + DIT_HEAD_DIM]
                    } else {
                        &khp[base..base + DIT_HEAD_DIM]
                    };
                    let ss: f32 = src.iter().map(|&v| v * v).sum();
                    let inv_rms = 1.0 / (ss / DIT_HEAD_DIM as f32 + NORM_EPS).sqrt();
                    let mut hnorm = [0.0_f32; DIT_HEAD_DIM];
                    for d in 0..DIT_HEAD_DIM {
                        hnorm[d] = nw[d] * src[d] * inv_rms;
                    }
                    let mut ref_h = hnorm;
                    if use_rope {
                        for i in 0..DIT_ROT_PAIRS {
                            let axis = i / DIT_ROPE_FREQS;
                            let fi = i % DIT_ROPE_FREQS;
                            let (s, c) = (posp[r * 3 + axis] * invp[fi]).sin_cos();
                            ref_h[i] = hnorm[i] * c - hnorm[i + DIT_ROT_PAIRS] * s;
                            ref_h[i + DIT_ROT_PAIRS] = hnorm[i + DIT_ROT_PAIRS] * c + hnorm[i] * s;
                        }
                    }
                    for (&gv, &rv) in got.iter().zip(ref_h.iter()) {
                        worst = worst.max((bf16_to_f32(gv) - rv).abs());
                    }
                }
            }
        }
        let label = if use_rope {
            "minimax_h3_dit_heads partial 3D split-half RoPE matches CPU"
        } else {
            "minimax_h3_dit_heads without RoPE matches CPU"
        };
        record_check(failures, pad_zero_ok && worst < BF16_TOL, label);
    }
}

/// Tests `minimax_h3_dit_attend` full dispatch, 1-/2-tile slicing, and CPU reference.
fn test_attend(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
    let k_attend = find_kernel(gpu, c"minimax_h3_dit_attend");
    let rows = 137usize;
    let padded = rows.div_ceil(TILE_M) * TILE_M;
    let total_tiles = (padded / TILE_M) as u32;
    let mut rng = 0x9988_7766_u32;

    let head_elems = DIT_HEADS * padded * DIT_HEAD_DIM;
    let mut qh = OwnedBuf::alloc(gpu, slot, head_elems * 2);
    let mut kh = OwnedBuf::alloc(gpu, slot, head_elems * 2);
    let mut vh = OwnedBuf::alloc(gpu, slot, head_elems * 2);
    let out = OwnedBuf::alloc(gpu, slot, rows * DIT_INNER * 4);

    qh.fill_bytes(0);
    kh.fill_bytes(0);
    vh.fill_bytes(0);
    for h in 0..DIT_HEADS {
        for r in 0..rows {
            let base = (h * padded + r) * DIT_HEAD_DIM;
            for d in 0..DIT_HEAD_DIM {
                qh.as_mut_slice::<u16>(head_elems)[base + d] =
                    f32_to_bf16(0.5 * rng_float(&mut rng));
                kh.as_mut_slice::<u16>(head_elems)[base + d] =
                    f32_to_bf16(0.5 * rng_float(&mut rng));
                vh.as_mut_slice::<u16>(head_elems)[base + d] =
                    f32_to_bf16(0.5 * rng_float(&mut rng));
            }
        }
    }

    let p = DitAttendParam {
        rows: rows as u32,
        padded: padded as u32,
        tile_offset: 0,
        slice_tiles: total_tiles,
    };
    // SAFETY: Bound buffers cover all 56 padded heads and `rows * DIT_INNER` output floats.
    unsafe {
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, k_attend);
        gpu_bind_buffer(&raw mut cmd, 0, qh.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, kh.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, vh.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, out.as_ptr(), 0);
        copy_param(&raw mut cmd, 4, &p);
        gpu_run_kernel(
            &raw mut cmd,
            total_tiles * DIT_HEADS as u32,
            1,
            1,
            MM_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);
    }

    // Verify 1-tile and 2-tile sliced dispatches match the full dispatch bit-for-bit.
    let out_bytes = rows * DIT_INNER * 4;
    {
        let mut out_sliced = OwnedBuf::alloc(gpu, slot, out_bytes);
        for step in [1_u32, 2] {
            out_sliced.fill_bytes(0);
            let mut t = 0_u32;
            while t < total_tiles {
                let st = (total_tiles - t).min(step);
                let sp = DitAttendParam {
                    rows: rows as u32,
                    padded: padded as u32,
                    tile_offset: t,
                    slice_tiles: st,
                };
                // SAFETY: Each slice writes disjoint query-tile rows into `out_sliced`.
                unsafe {
                    let mut scmd = gpu_begin(gpu);
                    gpu_select_kernel(&raw mut scmd, k_attend);
                    gpu_bind_buffer(&raw mut scmd, 0, qh.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut scmd, 1, kh.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut scmd, 2, vh.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut scmd, 3, out_sliced.as_ptr(), 0);
                    copy_param(&raw mut scmd, 4, &sp);
                    gpu_run_kernel(&raw mut scmd, st * DIT_HEADS as u32, 1, 1, MM_THREADS, 1, 1);
                    gpu_commit(&raw mut scmd);
                    gpu_sync(gpu);
                }
                t += step;
            }
            let label = if step == 1 {
                "minimax_h3_dit_attend 1-tile slicing matches full dispatch bit-for-bit"
            } else {
                "minimax_h3_dit_attend 2-tile slicing matches full dispatch bit-for-bit"
            };
            record_check(
                failures,
                out.as_slice::<u8>(out_bytes) == out_sliced.as_slice::<u8>(out_bytes),
                label,
            );
        }
    }

    let qp = qh.as_slice::<u16>(head_elems);
    let kp = kh.as_slice::<u16>(head_elems);
    let vp = vh.as_slice::<u16>(head_elems);
    let op = out.as_slice::<f32>(rows * DIT_INNER);
    let scale = 1.0 / (DIT_HEAD_DIM as f32).sqrt();
    let mut worst = 0.0_f32;
    let check_heads = [0usize, 17, 55];
    let mut scores = [0.0_f32; 137];
    for h in check_heads {
        for q in 0..rows {
            let mut mx = f32::NEG_INFINITY;
            let qbase = (h * padded + q) * DIT_HEAD_DIM;
            for (k, sc) in scores.iter_mut().enumerate() {
                let kbase = (h * padded + k) * DIT_HEAD_DIM;
                let mut dot = 0.0_f32;
                for d in 0..DIT_HEAD_DIM {
                    dot += bf16_to_f32(qp[qbase + d]) * bf16_to_f32(kp[kbase + d]);
                }
                *sc = dot * scale;
                if *sc > mx {
                    mx = *sc;
                }
            }
            let mut sum = 0.0_f32;
            for sc in &mut scores {
                *sc = (*sc - mx).exp();
                sum += *sc;
            }
            for d in 0..DIT_HEAD_DIM {
                let mut acc = 0.0_f32;
                for (k, &sc) in scores.iter().enumerate() {
                    let vbase = (h * padded + k) * DIT_HEAD_DIM;
                    acc += sc * bf16_to_f32(vp[vbase + d]);
                }
                let ref_val = acc / sum;
                let got = op[q * DIT_INNER + h * DIT_HEAD_DIM + d];
                worst = worst.max((got - ref_val).abs());
            }
        }
    }
    record_check(
        failures,
        worst < 2e-2,
        "minimax_h3_dit_attend bidirectional 56-head FlashAttention matches CPU",
    );
}

/// Runs all MiniMax-H3 DiT and TokenRefiner Metal GPU kernel checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_minimax_h3_dit() {
    let memory = memory_new();
    // SAFETY: Initializes a fresh shared slot and compiles the embedded Metal library.
    let (slot, gpu) = unsafe {
        let slot = memory_shared(memory);
        let mut source_bytes = 0usize;
        let source = kernel_library_source(&raw mut source_bytes);
        (slot, gpu_new(source, source_bytes))
    };

    let mut failures = 0usize;
    test_mm_bf16(gpu, slot, &mut failures);
    test_mm_f32(gpu, slot, &mut failures);
    test_adaln(gpu, slot, &mut failures);
    test_norm_mod_and_gate_add(gpu, slot, &mut failures);
    test_norm_mod_convrot(gpu, slot, &mut failures);
    test_heads(gpu, slot, &mut failures);
    test_attend(gpu, slot, &mut failures);

    // SAFETY: All GPU buffers have dropped; drain deferred releases and release `memory`.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_free(memory);
    }
    assert_eq!(failures, 0, "minimax_h3_dit: {failures} check(s) failed");
}
