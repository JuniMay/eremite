//! Metal GPU integration tests for Nemotron audio encoder and CTC kernels.

use core::ffi::{CStr, c_void};
use core::ptr;
use eremite_core::gpu::{
    Buf, Gpu, gpu_alloc, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes, gpu_find_kernel,
    gpu_free, gpu_new, gpu_return_freed_memory, gpu_run_kernel, gpu_select_kernel, gpu_sync,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{
    MemoryAccount, MemoryKind, MemorySlot, memory_account_init, memory_free, memory_new,
    memory_slot_init, memory_slot_remove,
};

unsafe extern "C" {
    /// Computes the single-precision Gauss error function from libm.
    fn erff(x: f32) -> f32;
}

/// Shared matrix and attention tile width matching `nemotron_audio.metal`.
const AUD_TILE: u32 = 64;
/// Row tile height for FP8 matrix multiplication matching `nemotron_audio.metal`.
const AUD_FP8_M_TILE: u32 = 128;
/// Threads per threadgroup for matrix multiplication and attention kernels.
const AUD_MM_THREADS: u32 = 128;
/// Threads per threadgroup for row-wise normalization, fusion, and log-softmax kernels.
const AUD_ROW_THREADS: u32 = 256;
/// Threads per threadgroup for packing and interleaving kernels.
const AUD_PACK_THREADS: u32 = 64;
/// Threads per threadgroup for subpixel upsampling.
const AUD_UPSAMPLE_THREADS: u32 = 256;
/// Activation selector for GELU.
const ACT_GELU: u32 = 1;
/// Activation selector for ReLU.
const ACT_RELU: u32 = 2;
/// LayerNorm variance epsilon.
const LN_EPS: f32 = 1e-5;
/// FP8 dequantization exponent correction factor (2^8).
const FP8_UNDO: f32 = 256.0;
/// Base-2 logarithm of Euler's number for Metal attention scaling.
const LOG2_E: f64 = core::f64::consts::LOG2_E;
/// Rotary position embedding frequency base.
const ROPE_BASE: f64 = 10000.0;
/// Bit shift between FP32 and BF16 representations.
const BF16_SHIFT: u32 = 16;
/// Half-ULP rounding bias for round-to-nearest-even BF16 conversion.
const BF16_HALF: u32 = 0x7FFF;
/// High-half mask retaining the BF16 bits inside an FP32 word.
const BF16_MASK: u32 = 0xFFFF_0000;
/// Maximum allowed absolute error for FP32 kernels.
const TOL_F32: f32 = 1e-4;
/// Maximum allowed absolute error for BF16-rounded kernels.
const TOL_BF16: f32 = 3e-2;
/// Maximum allowed absolute error for bidirectional flash attention.
const TOL_ATTN: f32 = 2e-2;

/// Parameter block for `nemo_aud_layernorm`.
#[repr(C)]
#[allow(dead_code)]
struct AudLnParam {
    /// Row width in elements.
    dim: u32,
    /// Non-zero to round output values to BF16.
    round: u32,
    /// LayerNorm epsilon.
    eps: f32,
}

/// Parameter block for `nemo_aud_f32_to_bf16`.
#[repr(C)]
#[allow(dead_code)]
struct AudPackParam {
    /// Active row count.
    rows: u32,
    /// Padded row count rounded to a tile multiple.
    padded_rows: u32,
    /// Column count per row.
    cols: u32,
}

/// Parameter block for `nemo_aud_mm_fp8` and `nemo_aud_mm_bf16`.
#[repr(C)]
#[allow(dead_code)]
struct AudMmParam {
    /// Active input rows.
    m: u32,
    /// Output width in columns.
    n: u32,
    /// Inner contraction width.
    k: u32,
    /// Padded weight row count.
    w_rows: u32,
    /// Activation mode selector.
    act: u32,
    /// Non-zero when a bias vector is added.
    has_bias: u32,
    /// Non-zero when a residual matrix is added.
    has_res: u32,
    /// Non-zero to round outputs to BF16.
    round: u32,
    /// FP8 per-tensor scale multiplied by 256.
    scale: f32,
}

/// Parameter block for `nemo_aud_qkv_prep`.
#[repr(C)]
#[allow(dead_code)]
struct AudQkvParam {
    /// Active sequence rows.
    rows: u32,
    /// Sequence stride aligned to 64 rows.
    seq_stride: u32,
    /// Attention head count.
    heads: u32,
    /// Dimension per attention head.
    head_dim: u32,
    /// Half of the rotary dimension count.
    half_rot: u32,
    /// Non-zero to apply per-head Q and K LayerNorm.
    qk_norm: u32,
    /// Per-head LayerNorm epsilon.
    eps: f32,
}

/// Parameter block for `nemo_aud_flash_attn_{64,80,128}`.
#[repr(C)]
#[allow(dead_code)]
struct AudAttnParam {
    /// Active sequence rows.
    rows: u32,
    /// Sequence stride aligned to 64 rows.
    seq_stride: u32,
    /// Attention head count.
    heads: u32,
    /// Attention scale multiplied by `log2(e)`.
    log2_scale: f32,
}

/// Parameter block for `nemo_aud_subpixel_upsample`.
#[repr(C)]
#[allow(dead_code)]
struct AudUpsampleParam {
    /// Encoder frame count.
    frames: u32,
    /// Input channel count per frame.
    in_ch: u32,
    /// Temporal upsampling factor.
    up_factor: u32,
}

/// Parameter block for `nemo_aud_diar_pool`.
#[repr(C)]
#[allow(dead_code)]
struct AudPoolParam {
    /// Encoder frame count.
    frames: u32,
    /// Temporal pooling factor.
    factor: u32,
    /// Speaker channel count.
    n_spk: u32,
}

/// Parameter block for `nemo_aud_fuse`.
#[repr(C)]
#[allow(dead_code)]
struct AudFuseParam {
    /// Active frame rows.
    rows: u32,
    /// ASR hidden dimension width.
    dim: u32,
    /// Speaker channel count.
    n_spk: u32,
    /// LayerNorm epsilon.
    eps: f32,
    /// Speaker probability binarization threshold.
    threshold: f32,
    /// Speaker infusion scale factor.
    scale: f32,
}

/// Parameter block for `nemo_ctc_interleave`.
#[repr(C)]
#[allow(dead_code)]
struct CtcInterleaveParam {
    /// Input frame count before 2x interleaving.
    frames: u32,
    /// Feature width per frame (multiple of 4).
    dim: u32,
}

/// Parameter block for `nemo_ctc_residual_add`.
#[repr(C)]
#[allow(dead_code)]
struct CtcResidParam {
    /// Number of `float4` vectors to process.
    count4: u32,
    /// Non-zero to round blended outputs to BF16.
    round: u32,
    /// Residual blend scale factor.
    scale: f32,
}

/// Parameter block for `nemo_ctc_log_softmax_gather`.
#[repr(C)]
#[allow(dead_code)]
struct CtcLogSoftmaxParam {
    /// Row count.
    rows: u32,
    /// Full CTC vocabulary size.
    vocab: u32,
    /// Number of gathered token indices per row.
    n_gather: u32,
}

/// Configuration for one QKV preparation and attention check.
struct QkvAttnCase {
    /// Number of attention heads.
    heads: usize,
    /// Width of each attention head.
    head_dim: usize,
    /// Half of the rotary dimension width.
    half_rot: usize,
    /// Whether per-head Q and K LayerNorm is enabled.
    qk_norm: bool,
    /// Human-readable check label.
    label: &'static str,
}

/// Owned Metal GPU buffer freed automatically when dropped.
struct OwnedBuf {
    /// Underlying Metal buffer descriptor.
    raw: Buf,
}

impl OwnedBuf {
    /// Allocates `bytes` on `gpu` billed to `slot`.
    fn alloc(gpu: *mut Gpu, slot: *mut MemorySlot, bytes: usize) -> Self {
        // SAFETY: `gpu` and `slot` stay live until after every `OwnedBuf` drops.
        let raw = unsafe { gpu_alloc(gpu, slot, bytes) };
        Self { raw }
    }

    /// Returns a raw pointer to the Metal buffer descriptor.
    fn as_ptr(&self) -> *const Buf {
        &raw const self.raw
    }

    /// Returns the CPU-visible memory as a shared typed slice of `len` elements.
    fn as_slice<T>(&self, len: usize) -> &[T] {
        assert!(len * core::mem::size_of::<T>() <= self.raw.size);
        // SAFETY: Unified Metal buffer is page-aligned and sized for `len` items of `T`.
        unsafe { core::slice::from_raw_parts(self.raw.ptr.cast::<T>(), len) }
    }

    /// Returns the CPU-visible memory as a mutable typed slice of `len` elements.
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

/// Shared GPU handle, accounting slot, deterministic RNG, and failure counter.
struct TestCtx {
    /// Live Metal GPU handle.
    gpu: *mut Gpu,
    /// Live memory accounting slot.
    slot: *mut MemorySlot,
    /// Deterministic LCG state for reproducible input tensors.
    rng_state: u64,
    /// Count of failed checks.
    failures: usize,
}

impl TestCtx {
    /// Allocates an owned Metal buffer of `bytes` bytes.
    fn alloc(&self, bytes: usize) -> OwnedBuf {
        OwnedBuf::alloc(self.gpu, self.slot, bytes)
    }

    /// Resolves a compiled Metal kernel by NUL-terminated name.
    fn kernel(&self, name: &CStr) -> i32 {
        // SAFETY: `self.gpu` is a live GPU handle and `name` is NUL-terminated.
        unsafe { gpu_find_kernel(self.gpu, name.as_ptr()) }
    }

    /// Returns a deterministic pseudo-random float in `[-1, 1]`.
    fn randf(&mut self) -> f32 {
        self.rng_state = self
            .rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let centered = ((self.rng_state >> 33) as i32) - (1 << 30);
        centered as f32 / (1 << 30) as f32
    }

    /// Records and prints a single check outcome.
    fn check(&mut self, ok: bool, message: &str) {
        println!("{}: {message}", if ok { "ok" } else { "FAIL" });
        if !ok {
            self.failures += 1;
        }
    }
}

/// Rounds `v` to BF16 using round-to-nearest ties-to-even.
fn rbf(v: f32) -> f32 {
    let mut u = v.to_bits();
    u = u
        .wrapping_add(BF16_HALF)
        .wrapping_add((u >> BF16_SHIFT) & 1)
        & BF16_MASK;
    f32::from_bits(u)
}

/// Encodes `v` as a raw BF16 bit pattern.
fn f32_to_bf16(v: f32) -> u16 {
    (rbf(v).to_bits() >> BF16_SHIFT) as u16
}

/// Decodes a raw BF16 bit pattern to FP32.
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << BF16_SHIFT)
}

/// Decodes a finite FP8 E4M3FN byte to FP32.
fn decode_e4m3(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = i32::from((b >> 3) & 0xF);
    let man = f32::from(b & 0x7);
    let v = if exp == 0 {
        (man / 8.0) * 2.0_f32.powi(-6)
    } else {
        (1.0 + man / 8.0) * 2.0_f32.powi(exp - 7)
    };
    if sign != 0 { -v } else { v }
}

/// Computes the exact GELU reference value using libm `erff`.
fn ref_gelu(x: f32) -> f32 {
    // SAFETY: `erff` is a pure libm function taking any `f32`.
    let e = unsafe { erff(x * core::f32::consts::FRAC_1_SQRT_2) };
    0.5 * x * (1.0 + e)
}

/// Returns the maximum absolute difference between `a` and `b`, or infinity on non-finite values.
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0_f32;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        if !av.is_finite() || !bv.is_finite() {
            return f32::INFINITY;
        }
        let d = (av - bv).abs();
        if d > m {
            m = d;
        }
    }
    m
}

/// Verifies `nemo_aud_layernorm` against an FP32 CPU reference.
fn test_layernorm(ctx: &mut TestCtx) {
    const ROWS: usize = 13;
    const DIM: usize = 1280;
    let mut bx = ctx.alloc(ROWS * DIM * core::mem::size_of::<f32>());
    let mut bw = ctx.alloc(DIM * core::mem::size_of::<f32>());
    let mut bb = ctx.alloc(DIM * core::mem::size_of::<f32>());
    let by = ctx.alloc(ROWS * DIM * core::mem::size_of::<f32>());

    for v in bx.as_mut_slice::<f32>(ROWS * DIM) {
        *v = ctx.randf() * 3.0 + 1.5;
    }
    for (wv, bv) in bw
        .as_mut_slice::<f32>(DIM)
        .iter_mut()
        .zip(bb.as_mut_slice::<f32>(DIM).iter_mut())
    {
        *wv = ctx.randf() + 1.0;
        *bv = ctx.randf() * 0.5;
    }

    let p = AudLnParam {
        dim: DIM as u32,
        round: 0,
        eps: LN_EPS,
    };
    let k_ln = ctx.kernel(c"nemo_aud_layernorm");
    // SAFETY: All bound buffers match the parameter dimensions and live past `gpu_sync`.
    unsafe {
        let mut cb = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cb, k_ln);
        gpu_bind_buffer(&raw mut cb, 0, bx.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, bb.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 3, by.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            4,
            (&raw const p).cast::<c_void>(),
            core::mem::size_of_val(&p),
        );
        gpu_run_kernel(&raw mut cb, ROWS as u32, 1, 1, AUD_ROW_THREADS, 1, 1);
        gpu_commit(&raw mut cb);
        gpu_sync(ctx.gpu);
    }

    let x = bx.as_slice::<f32>(ROWS * DIM);
    let w = bw.as_slice::<f32>(DIM);
    let b = bb.as_slice::<f32>(DIM);
    let mut ref_out = vec![0.0_f32; ROWS * DIM];
    for r in 0..ROWS {
        let xr = &x[r * DIM..(r + 1) * DIM];
        let mean = xr.iter().map(|&v| f64::from(v)).sum::<f64>() / DIM as f64;
        let var = xr
            .iter()
            .map(|&v| {
                let df = f64::from(v) - mean;
                df * df
            })
            .sum::<f64>();
        let inv = 1.0 / (var / DIM as f64 + f64::from(LN_EPS)).sqrt();
        let rr = &mut ref_out[r * DIM..(r + 1) * DIM];
        for d in 0..DIM {
            rr[d] = (((f64::from(xr[d]) - mean) * inv) * f64::from(w[d]) + f64::from(b[d])) as f32;
        }
    }
    let err = max_diff(by.as_slice::<f32>(ROWS * DIM), &ref_out);
    ctx.check(
        err < TOL_F32,
        &format!("nemo_aud_layernorm matches CPU (max={err:.2e})"),
    );
}

/// Verifies `nemo_aud_f32_to_bf16` and `nemo_aud_mm_fp8` with bias, GELU, and residual add.
fn test_mm_fp8(ctx: &mut TestCtx) {
    const M: usize = 135;
    const N: usize = 192;
    const K: usize = 256;
    let m_pad = M.div_ceil(AUD_FP8_M_TILE as usize) * AUD_FP8_M_TILE as usize;
    let mut bw = ctx.alloc(N * K);
    let mut bx = ctx.alloc(M * K * core::mem::size_of::<f32>());
    let bx_bf = ctx.alloc(m_pad * K * core::mem::size_of::<u16>());
    let mut bb = ctx.alloc(N * core::mem::size_of::<f32>());
    let mut br = ctx.alloc(M * N * core::mem::size_of::<f32>());
    let by = ctx.alloc(M * N * core::mem::size_of::<f32>());

    for (i, wv) in bw.as_mut_slice::<u8>(N * K).iter_mut().enumerate() {
        let mut code = ((i * 37 + 11) & 0x77) as u8;
        if (i & 3) == 1 {
            code |= 0x80;
        }
        *wv = code;
    }
    for v in bx.as_mut_slice::<f32>(M * K) {
        *v = rbf(ctx.randf() * 0.5);
    }
    for v in bb.as_mut_slice::<f32>(N) {
        *v = rbf(ctx.randf() * 0.25);
    }
    for v in br.as_mut_slice::<f32>(M * N) {
        *v = rbf(ctx.randf() * 0.5);
    }

    let w_scale = 0.00125_f32;
    let pp = AudPackParam {
        rows: M as u32,
        padded_rows: m_pad as u32,
        cols: K as u32,
    };
    let mp = AudMmParam {
        m: M as u32,
        n: N as u32,
        k: K as u32,
        w_rows: N as u32,
        act: ACT_GELU,
        has_bias: 1,
        has_res: 1,
        round: 1,
        scale: w_scale * FP8_UNDO,
    };
    let k_pack = ctx.kernel(c"nemo_aud_f32_to_bf16");
    let k_mm = ctx.kernel(c"nemo_aud_mm_fp8");
    let gx = (K as u32 / 4).div_ceil(AUD_PACK_THREADS);
    let tm = (m_pad as u32) / AUD_FP8_M_TILE;
    let tn = (N as u32).div_ceil(AUD_TILE);

    // SAFETY: All bound buffers match kernel sizes and remain live through `gpu_sync`.
    unsafe {
        let mut cb = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cb, k_pack);
        gpu_bind_buffer(&raw mut cb, 0, bx.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bx_bf.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            2,
            (&raw const pp).cast::<c_void>(),
            core::mem::size_of_val(&pp),
        );
        gpu_run_kernel(&raw mut cb, gx, m_pad as u32, 1, AUD_PACK_THREADS, 1, 1);

        gpu_select_kernel(&raw mut cb, k_mm);
        gpu_bind_buffer(&raw mut cb, 0, bw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bx_bf.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, bb.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 3, br.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 4, by.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            5,
            (&raw const mp).cast::<c_void>(),
            core::mem::size_of_val(&mp),
        );
        gpu_run_kernel(&raw mut cb, tm * tn, 1, 1, AUD_MM_THREADS, 1, 1);
        gpu_commit(&raw mut cb);
        gpu_sync(ctx.gpu);
    }

    let w = bw.as_slice::<u8>(N * K);
    let x = bx.as_slice::<f32>(M * K);
    let b = bb.as_slice::<f32>(N);
    let res = br.as_slice::<f32>(M * N);
    let mut ref_out = vec![0.0_f32; M * N];
    for m in 0..M {
        let xm = &x[m * K..(m + 1) * K];
        for n in 0..N {
            let wn = &w[n * K..(n + 1) * K];
            let mut acc = 0.0_f64;
            for (&xv, &wv) in xm.iter().zip(wn.iter()) {
                acc += f64::from(xv) * f64::from(decode_e4m3(wv));
            }
            let v = rbf(acc as f32 * w_scale + b[n]);
            let v = rbf(ref_gelu(v));
            ref_out[m * N + n] = rbf(v + res[m * N + n]);
        }
    }
    let err = max_diff(by.as_slice::<f32>(M * N), &ref_out);
    ctx.check(
        err < TOL_BF16,
        &format!("nemo_aud_mm_fp8 + bias + GELU + res (max={err:.2e})"),
    );
}

/// Verifies `nemo_aud_mm_bf16` for narrow padded output `N = 8` with bias and ReLU.
fn test_mm_bf16(ctx: &mut TestCtx) {
    const M: usize = 75;
    const N: usize = 8;
    const W_ROWS: usize = 64;
    const K: usize = 192;
    let mut bw = ctx.alloc(W_ROWS * K * core::mem::size_of::<u16>());
    let mut bx = ctx.alloc(M * K * core::mem::size_of::<f32>());
    let mut bb = ctx.alloc(N * core::mem::size_of::<f32>());
    let by = ctx.alloc(M * N * core::mem::size_of::<f32>());

    let w_all = bw.as_mut_slice::<u16>(W_ROWS * K);
    w_all.fill(0);
    for wv in &mut w_all[..N * K] {
        *wv = f32_to_bf16(ctx.randf() * 0.5);
    }
    for v in bx.as_mut_slice::<f32>(M * K) {
        *v = rbf(ctx.randf() * 0.5);
    }
    for v in bb.as_mut_slice::<f32>(N) {
        *v = rbf(ctx.randf() * 0.2);
    }

    let mp = AudMmParam {
        m: M as u32,
        n: N as u32,
        k: K as u32,
        w_rows: W_ROWS as u32,
        act: ACT_RELU,
        has_bias: 1,
        has_res: 0,
        round: 1,
        scale: 0.0,
    };
    let tm = (M as u32).div_ceil(AUD_TILE);
    let tn = (N as u32).div_ceil(AUD_TILE);
    let k_mm = ctx.kernel(c"nemo_aud_mm_bf16");
    // SAFETY: All bound buffers match parameter dimensions and live past `gpu_sync`.
    unsafe {
        let mut cb = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cb, k_mm);
        gpu_bind_buffer(&raw mut cb, 0, bw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bx.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, bb.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 3, by.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 4, by.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            5,
            (&raw const mp).cast::<c_void>(),
            core::mem::size_of_val(&mp),
        );
        gpu_run_kernel(&raw mut cb, tm * tn, 1, 1, AUD_MM_THREADS, 1, 1);
        gpu_commit(&raw mut cb);
        gpu_sync(ctx.gpu);
    }

    let w = bw.as_slice::<u16>(W_ROWS * K);
    let x = bx.as_slice::<f32>(M * K);
    let b = bb.as_slice::<f32>(N);
    let mut ref_out = vec![0.0_f32; M * N];
    for m in 0..M {
        let xm = &x[m * K..(m + 1) * K];
        for n in 0..N {
            let wn = &w[n * K..(n + 1) * K];
            let mut acc = 0.0_f64;
            for (&xv, &wv) in xm.iter().zip(wn.iter()) {
                acc += f64::from(xv) * f64::from(bf16_to_f32(wv));
            }
            let v = rbf(acc as f32 + b[n]);
            ref_out[m * N + n] = v.max(0.0);
        }
    }
    let err = max_diff(by.as_slice::<f32>(M * N), &ref_out);
    ctx.check(
        err < TOL_BF16,
        &format!("nemo_aud_mm_bf16 narrow N=8 + bias + ReLU (max={err:.2e})"),
    );
}

/// Verifies `nemo_aud_qkv_prep` and bidirectional `nemo_aud_flash_attn_{64,80,128}`.
fn test_qkv_and_attn(ctx: &mut TestCtx, case: &QkvAttnCase) {
    const ROWS: usize = 77;
    let heads = case.heads;
    let head_dim = case.head_dim;
    let half_rot = case.half_rot;
    let seq_stride = ROWS.div_ceil(AUD_TILE as usize) * AUD_TILE as usize;
    let d_model = heads * head_dim;

    let mut bqkv = ctx.alloc(ROWS * 3 * d_model * core::mem::size_of::<f32>());
    let mut bqnw = ctx.alloc(head_dim * core::mem::size_of::<f32>());
    let mut bqnb = ctx.alloc(head_dim * core::mem::size_of::<f32>());
    let mut bknw = ctx.alloc(head_dim * core::mem::size_of::<f32>());
    let mut bknb = ctx.alloc(head_dim * core::mem::size_of::<f32>());
    let mut bcos = ctx.alloc(ROWS * half_rot * core::mem::size_of::<f32>());
    let mut bsin = ctx.alloc(ROWS * half_rot * core::mem::size_of::<f32>());
    let hm_bytes = heads * seq_stride * head_dim * core::mem::size_of::<u16>();
    let bq = ctx.alloc(hm_bytes);
    let bk = ctx.alloc(hm_bytes);
    let bv = ctx.alloc(hm_bytes);
    let bout = ctx.alloc(ROWS * d_model * core::mem::size_of::<f32>());

    for v in bqkv.as_mut_slice::<f32>(ROWS * 3 * d_model) {
        *v = rbf(ctx.randf() * 0.6);
    }
    for d in 0..head_dim {
        bqnw.as_mut_slice::<f32>(head_dim)[d] = 0.8 + 0.4 * ctx.randf();
        bqnb.as_mut_slice::<f32>(head_dim)[d] = 0.1 * ctx.randf();
        bknw.as_mut_slice::<f32>(head_dim)[d] = 0.8 + 0.4 * ctx.randf();
        bknb.as_mut_slice::<f32>(head_dim)[d] = 0.1 * ctx.randf();
    }
    let d_rot = 2 * half_rot;
    for r in 0..ROWS {
        for j in 0..half_rot {
            let inv = 1.0 / ROPE_BASE.powf((2 * j) as f64 / d_rot as f64);
            let angle = r as f64 * inv;
            bcos.as_mut_slice::<f32>(ROWS * half_rot)[r * half_rot + j] = rbf(angle.cos() as f32);
            bsin.as_mut_slice::<f32>(ROWS * half_rot)[r * half_rot + j] = rbf(angle.sin() as f32);
        }
    }

    let qp = AudQkvParam {
        rows: ROWS as u32,
        seq_stride: seq_stride as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        half_rot: half_rot as u32,
        qk_norm: u32::from(case.qk_norm),
        eps: LN_EPS,
    };
    let ap = AudAttnParam {
        rows: ROWS as u32,
        seq_stride: seq_stride as u32,
        heads: heads as u32,
        log2_scale: (LOG2_E / (head_dim as f64).sqrt()) as f32,
    };
    let attn_name = match head_dim {
        128 => c"nemo_aud_flash_attn_128",
        80 => c"nemo_aud_flash_attn_80",
        _ => c"nemo_aud_flash_attn_64",
    };
    let k_qkv = ctx.kernel(c"nemo_aud_qkv_prep");
    let k_attn = ctx.kernel(attn_name);

    // SAFETY: All bound buffers match parameter shapes and stay alive through `gpu_sync`.
    unsafe {
        let mut cb = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cb, k_qkv);
        gpu_bind_buffer(&raw mut cb, 0, bqkv.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bqnw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, bqnb.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 3, bknw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 4, bknb.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 5, bcos.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 6, bsin.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 7, bq.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 8, bk.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 9, bv.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            10,
            (&raw const qp).cast::<c_void>(),
            core::mem::size_of_val(&qp),
        );
        gpu_run_kernel(
            &raw mut cb,
            heads as u32,
            seq_stride as u32,
            1,
            head_dim as u32,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cb, k_attn);
        gpu_bind_buffer(&raw mut cb, 0, bq.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bk.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, bv.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 3, bout.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            4,
            (&raw const ap).cast::<c_void>(),
            core::mem::size_of_val(&ap),
        );
        gpu_run_kernel(
            &raw mut cb,
            (seq_stride as u32) / AUD_TILE,
            heads as u32,
            1,
            AUD_MM_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cb);
        gpu_sync(ctx.gpu);
    }

    let qkv = bqkv.as_slice::<f32>(ROWS * 3 * d_model);
    let qnw = bqnw.as_slice::<f32>(head_dim);
    let qnb = bqnb.as_slice::<f32>(head_dim);
    let knw = bknw.as_slice::<f32>(head_dim);
    let knb = bknb.as_slice::<f32>(head_dim);
    let ctab = bcos.as_slice::<f32>(ROWS * half_rot);
    let stab = bsin.as_slice::<f32>(ROWS * half_rot);

    let mut qr = vec![0.0_f32; heads * ROWS * head_dim];
    let mut kr = vec![0.0_f32; heads * ROWS * head_dim];
    let mut vr = vec![0.0_f32; heads * ROWS * head_dim];
    let mut qv = [0.0_f32; 128];
    let mut kv = [0.0_f32; 128];

    for r in 0..ROWS {
        for h in 0..heads {
            for d in 0..head_dim {
                let base = r * 3 * d_model + h * head_dim + d;
                qv[d] = qkv[base];
                kv[d] = qkv[base + d_model];
                vr[(h * ROWS + r) * head_dim + d] = qkv[base + 2 * d_model];
            }
            if case.qk_norm {
                let mut qm = 0.0_f64;
                let mut km = 0.0_f64;
                for d in 0..head_dim {
                    qm += f64::from(qv[d]);
                    km += f64::from(kv[d]);
                }
                qm /= head_dim as f64;
                km /= head_dim as f64;
                let mut qvar = 0.0_f64;
                let mut kvar = 0.0_f64;
                for d in 0..head_dim {
                    let qd = f64::from(qv[d]) - qm;
                    let kd = f64::from(kv[d]) - km;
                    qvar += qd * qd;
                    kvar += kd * kd;
                }
                let qinv = 1.0 / (qvar / head_dim as f64 + f64::from(LN_EPS)).sqrt();
                let kinv = 1.0 / (kvar / head_dim as f64 + f64::from(LN_EPS)).sqrt();
                for d in 0..head_dim {
                    qv[d] = rbf(((f64::from(qv[d]) - qm) * qinv * f64::from(qnw[d])
                        + f64::from(qnb[d])) as f32);
                    kv[d] = rbf(((f64::from(kv[d]) - km) * kinv * f64::from(knw[d])
                        + f64::from(knb[d])) as f32);
                }
            }
            for d in 0..head_dim {
                let (qo, ko) = if d < half_rot {
                    let c = ctab[r * half_rot + d];
                    let s = stab[r * half_rot + d];
                    (
                        qv[d] * c - qv[d + half_rot] * s,
                        kv[d] * c - kv[d + half_rot] * s,
                    )
                } else if d < d_rot {
                    let j = d - half_rot;
                    let c = ctab[r * half_rot + j];
                    let s = stab[r * half_rot + j];
                    (qv[d] * c + qv[j] * s, kv[d] * c + kv[j] * s)
                } else {
                    (qv[d], kv[d])
                };
                qr[(h * ROWS + r) * head_dim + d] = rbf(qo);
                kr[(h * ROWS + r) * head_dim + d] = rbf(ko);
            }
        }
    }

    let mut ref_out = vec![0.0_f32; ROWS * d_model];
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut scores = [0.0_f64; ROWS];
    for h in 0..heads {
        for r in 0..ROWS {
            let mut mx = f64::NEG_INFINITY;
            let qrow = &qr[(h * ROWS + r) * head_dim..(h * ROWS + r + 1) * head_dim];
            for (c, score) in scores.iter_mut().enumerate() {
                let krow = &kr[(h * ROWS + c) * head_dim..(h * ROWS + c + 1) * head_dim];
                let mut dot = 0.0_f64;
                for (&qval, &kval) in qrow.iter().zip(krow.iter()) {
                    dot += f64::from(qval) * f64::from(kval);
                }
                *score = dot * scale;
                if *score > mx {
                    mx = *score;
                }
            }
            let mut sum = 0.0_f64;
            for score in &mut scores {
                *score = (*score - mx).exp();
                sum += *score;
            }
            for d in 0..head_dim {
                let mut acc = 0.0_f64;
                for (c, &score) in scores.iter().enumerate() {
                    acc += (score / sum) * f64::from(vr[(h * ROWS + c) * head_dim + d]);
                }
                ref_out[r * d_model + h * head_dim + d] = rbf(acc as f32);
            }
        }
    }
    let err = max_diff(bout.as_slice::<f32>(ROWS * d_model), &ref_out);
    ctx.check(
        err < TOL_ATTN,
        &format!("qkv_prep + flash_attn ({}, max={err:.2e})", case.label),
    );
}

/// Verifies `nemo_aud_subpixel_upsample`, `nemo_aud_diar_pool`, and `nemo_aud_fuse`.
fn test_diar_head_and_fuse(ctx: &mut TestCtx) {
    const FRAMES: usize = 11;
    const IN_CH: usize = 192;
    const UP: usize = 8;
    const SPK: usize = 8;
    const DIM: usize = 1280;
    const OUT_CH: usize = UP * IN_CH;

    let mut bx = ctx.alloc(FRAMES * IN_CH * core::mem::size_of::<f32>());
    let mut bw = ctx.alloc(OUT_CH * IN_CH * 3 * core::mem::size_of::<u16>());
    let mut bb = ctx.alloc(OUT_CH * core::mem::size_of::<f32>());
    let by = ctx.alloc(FRAMES * UP * IN_CH * core::mem::size_of::<f32>());

    for v in bx.as_mut_slice::<f32>(FRAMES * IN_CH) {
        *v = rbf(ctx.randf() * 0.5);
    }
    for v in bw.as_mut_slice::<u16>(OUT_CH * IN_CH * 3) {
        *v = f32_to_bf16(ctx.randf() * 0.1);
    }
    for v in bb.as_mut_slice::<f32>(OUT_CH) {
        *v = rbf(ctx.randf() * 0.2);
    }

    let up = AudUpsampleParam {
        frames: FRAMES as u32,
        in_ch: IN_CH as u32,
        up_factor: UP as u32,
    };
    let k_up = ctx.kernel(c"nemo_aud_subpixel_upsample");
    let gx = (OUT_CH as u32).div_ceil(AUD_UPSAMPLE_THREADS);
    // SAFETY: All bound buffers match parameter sizes and stay alive past `gpu_sync`.
    unsafe {
        let mut cb = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cb, k_up);
        gpu_bind_buffer(&raw mut cb, 0, bx.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, bb.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 3, by.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            4,
            (&raw const up).cast::<c_void>(),
            core::mem::size_of_val(&up),
        );
        gpu_run_kernel(
            &raw mut cb,
            gx,
            FRAMES as u32,
            1,
            AUD_UPSAMPLE_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cb);
        gpu_sync(ctx.gpu);
    }

    let x = bx.as_slice::<f32>(FRAMES * IN_CH);
    let w = bw.as_slice::<u16>(OUT_CH * IN_CH * 3);
    let b = bb.as_slice::<f32>(OUT_CH);
    let mut ref_up = vec![0.0_f32; FRAMES * UP * IN_CH];
    for f in 0..FRAMES {
        for oc in 0..OUT_CH {
            let mut acc = f64::from(b[oc]);
            for ic in 0..IN_CH {
                for k in 0..3isize {
                    let sf = f as isize + k - 1;
                    if (0..FRAMES as isize).contains(&sf) {
                        acc += f64::from(bf16_to_f32(w[(oc * IN_CH + ic) * 3 + k as usize]))
                            * f64::from(x[sf as usize * IN_CH + ic]);
                    }
                }
            }
            let u = oc / IN_CH;
            let c = oc % IN_CH;
            ref_up[(f * UP + u) * IN_CH + c] = rbf(acc as f32).max(0.0);
        }
    }
    let up_err = max_diff(by.as_slice::<f32>(FRAMES * UP * IN_CH), &ref_up);
    ctx.check(
        up_err < TOL_BF16,
        &format!("nemo_aud_subpixel_upsample + ReLU (max={up_err:.2e})"),
    );

    let mut blogits = ctx.alloc(FRAMES * UP * SPK * core::mem::size_of::<f32>());
    let bprobs = ctx.alloc(FRAMES * SPK * core::mem::size_of::<f32>());
    let mut basr = ctx.alloc(FRAMES * DIM * core::mem::size_of::<f32>());
    let mut banw = ctx.alloc(DIM * core::mem::size_of::<f32>());
    let mut banb = ctx.alloc(DIM * core::mem::size_of::<f32>());
    let mut bdnw = ctx.alloc(SPK * core::mem::size_of::<f32>());
    let mut bdnb = ctx.alloc(SPK * core::mem::size_of::<f32>());
    let mut bkern = ctx.alloc(SPK * DIM * core::mem::size_of::<f32>());
    let bfused = ctx.alloc(FRAMES * DIM * core::mem::size_of::<f32>());

    for v in blogits.as_mut_slice::<f32>(FRAMES * UP * SPK) {
        *v = ctx.randf() * 3.0;
    }
    for v in basr.as_mut_slice::<f32>(FRAMES * DIM) {
        *v = rbf(ctx.randf() * 2.0);
    }
    for d in 0..DIM {
        banw.as_mut_slice::<f32>(DIM)[d] = 1.0 + 0.2 * ctx.randf();
        banb.as_mut_slice::<f32>(DIM)[d] = 0.1 * ctx.randf();
    }
    for s in 0..SPK {
        bdnw.as_mut_slice::<f32>(SPK)[s] = 1.0 + 0.2 * ctx.randf();
        bdnb.as_mut_slice::<f32>(SPK)[s] = 0.1 * ctx.randf();
    }
    for v in bkern.as_mut_slice::<f32>(SPK * DIM) {
        *v = rbf(ctx.randf());
    }

    let pp = AudPoolParam {
        frames: FRAMES as u32,
        factor: UP as u32,
        n_spk: SPK as u32,
    };
    let fp = AudFuseParam {
        rows: FRAMES as u32,
        dim: DIM as u32,
        n_spk: SPK as u32,
        eps: LN_EPS,
        threshold: 0.5,
        scale: 1.0,
    };
    let k_pool = ctx.kernel(c"nemo_aud_diar_pool");
    let k_fuse = ctx.kernel(c"nemo_aud_fuse");
    // SAFETY: All bound buffers match parameter sizes and stay alive past `gpu_sync`.
    unsafe {
        let mut cb = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cb, k_pool);
        gpu_bind_buffer(&raw mut cb, 0, blogits.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bprobs.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            2,
            (&raw const pp).cast::<c_void>(),
            core::mem::size_of_val(&pp),
        );
        gpu_run_kernel(&raw mut cb, 1, FRAMES as u32, 1, SPK as u32, 1, 1);

        gpu_select_kernel(&raw mut cb, k_fuse);
        gpu_bind_buffer(&raw mut cb, 0, basr.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bprobs.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, banw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 3, banb.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 4, bdnw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 5, bdnb.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 6, bkern.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 7, bfused.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            8,
            (&raw const fp).cast::<c_void>(),
            core::mem::size_of_val(&fp),
        );
        gpu_run_kernel(&raw mut cb, FRAMES as u32, 1, 1, AUD_ROW_THREADS, 1, 1);
        gpu_commit(&raw mut cb);
        gpu_sync(ctx.gpu);
    }

    let logits = blogits.as_slice::<f32>(FRAMES * UP * SPK);
    let mut ref_p = [0.0_f32; FRAMES * SPK];
    for f in 0..FRAMES {
        for s in 0..SPK {
            let mut acc = 0.0_f64;
            for u in 0..UP {
                let v = f64::from(logits[(f * UP + u) * SPK + s]);
                acc += 1.0 / (1.0 + (-v).exp());
            }
            ref_p[f * SPK + s] = (acc / UP as f64) as f32;
        }
    }
    let p_err = max_diff(bprobs.as_slice::<f32>(FRAMES * SPK), &ref_p);
    ctx.check(
        p_err < TOL_F32,
        &format!("nemo_aud_diar_pool matches CPU (max={p_err:.2e})"),
    );

    let asr = basr.as_slice::<f32>(FRAMES * DIM);
    let anw = banw.as_slice::<f32>(DIM);
    let anb = banb.as_slice::<f32>(DIM);
    let dnw = bdnw.as_slice::<f32>(SPK);
    let dnb = bdnb.as_slice::<f32>(SPK);
    let kern = bkern.as_slice::<f32>(SPK * DIM);
    let mut ref_f = vec![0.0_f32; FRAMES * DIM];
    for f in 0..FRAMES {
        let mut sf = [0.0_f64; SPK];
        let mut dm = 0.0_f64;
        for (s, sfv) in sf.iter_mut().enumerate() {
            *sfv = if ref_p[f * SPK + s] > 0.5 { 1.0 } else { 0.0 };
            dm += *sfv;
        }
        dm /= SPK as f64;
        let dv = sf.iter().map(|&v| (v - dm) * (v - dm)).sum::<f64>();
        let dinv = 1.0 / (dv / SPK as f64 + f64::from(LN_EPS)).sqrt();
        let mut dn = [0.0_f32; SPK];
        for s in 0..SPK {
            dn[s] = rbf(((sf[s] - dm) * dinv * f64::from(dnw[s]) + f64::from(dnb[s])) as f32);
        }

        let ar = &asr[f * DIM..(f + 1) * DIM];
        let am = ar.iter().map(|&v| f64::from(v)).sum::<f64>() / DIM as f64;
        let av = ar
            .iter()
            .map(|&v| (f64::from(v) - am) * (f64::from(v) - am))
            .sum::<f64>();
        let ainv = 1.0 / (av / DIM as f64 + f64::from(LN_EPS)).sqrt();
        for d in 0..DIM {
            let an = rbf(
                ((f64::from(ar[d]) - am) * ainv * f64::from(anw[d]) + f64::from(anb[d])) as f32,
            );
            let mut inf = 0.0_f32;
            for (s, &dnv) in dn.iter().enumerate() {
                inf += dnv * kern[s * DIM + d];
            }
            ref_f[f * DIM + d] = rbf(an + rbf(inf));
        }
    }
    let f_err = max_diff(bfused.as_slice::<f32>(FRAMES * DIM), &ref_f);
    ctx.check(
        f_err < TOL_BF16,
        &format!("nemo_aud_fuse matches CPU (max={f_err:.2e})"),
    );
}

/// Verifies `nemo_ctc_interleave`, `nemo_ctc_residual_add`, and `nemo_ctc_log_softmax_gather`.
fn test_ctc_kernels(ctx: &mut TestCtx) {
    const FRAMES: usize = 11;
    const DIM: usize = 1280;
    const UP: usize = 2 * FRAMES;
    const VOCAB: usize = 23_863;
    const GATHER: usize = 37;
    const RESID_SCALE: f32 = 0.1;
    const RESID_THREADS: u32 = 256;

    let mut beven = ctx.alloc(FRAMES * DIM * core::mem::size_of::<f32>());
    let mut bodd = ctx.alloc(FRAMES * DIM * core::mem::size_of::<f32>());
    let bup = ctx.alloc(UP * DIM * core::mem::size_of::<f32>());
    let mut bbridged = ctx.alloc(UP * DIM * core::mem::size_of::<f32>());
    let bblend = ctx.alloc(UP * DIM * core::mem::size_of::<f32>());

    for i in 0..FRAMES * DIM {
        beven.as_mut_slice::<f32>(FRAMES * DIM)[i] = ctx.randf() * 2.0;
        bodd.as_mut_slice::<f32>(FRAMES * DIM)[i] = ctx.randf() * 2.0;
    }
    for v in bbridged.as_mut_slice::<f32>(UP * DIM) {
        *v = ctx.randf() * 3.0;
    }

    let ip = CtcInterleaveParam {
        frames: FRAMES as u32,
        dim: DIM as u32,
    };
    let count4 = ((UP * DIM) / 4) as u32;
    let rp = CtcResidParam {
        count4,
        round: 1,
        scale: RESID_SCALE,
    };
    let k_inter = ctx.kernel(c"nemo_ctc_interleave");
    let k_resid = ctx.kernel(c"nemo_ctc_residual_add");

    // SAFETY: All bound buffers match parameter sizes and stay alive past `gpu_sync`.
    unsafe {
        let mut cb = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cb, k_inter);
        gpu_bind_buffer(&raw mut cb, 0, beven.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bodd.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, bup.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            3,
            (&raw const ip).cast::<c_void>(),
            core::mem::size_of_val(&ip),
        );
        gpu_run_kernel(
            &raw mut cb,
            (DIM as u32 / 4).div_ceil(AUD_PACK_THREADS),
            FRAMES as u32,
            1,
            AUD_PACK_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cb, k_resid);
        gpu_bind_buffer(&raw mut cb, 0, bup.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bbridged.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, bblend.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            3,
            (&raw const rp).cast::<c_void>(),
            core::mem::size_of_val(&rp),
        );
        gpu_run_kernel(
            &raw mut cb,
            count4.div_ceil(RESID_THREADS),
            1,
            1,
            RESID_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cb);
        gpu_sync(ctx.gpu);
    }

    let even = beven.as_slice::<f32>(FRAMES * DIM);
    let odd = bodd.as_slice::<f32>(FRAMES * DIM);
    let bridged = bbridged.as_slice::<f32>(UP * DIM);
    let mut ref_up = vec![0.0_f32; UP * DIM];
    for f in 0..FRAMES {
        ref_up[(2 * f) * DIM..(2 * f + 1) * DIM].copy_from_slice(&even[f * DIM..(f + 1) * DIM]);
        ref_up[(2 * f + 1) * DIM..(2 * f + 2) * DIM].copy_from_slice(&odd[f * DIM..(f + 1) * DIM]);
    }
    let mut ref_blend = vec![0.0_f32; UP * DIM];
    for ((rb, &ru), &br) in ref_blend.iter_mut().zip(ref_up.iter()).zip(bridged.iter()) {
        *rb = rbf(ru + RESID_SCALE * br);
    }
    let up_err = max_diff(bup.as_slice::<f32>(UP * DIM), &ref_up);
    let bl_err = max_diff(bblend.as_slice::<f32>(UP * DIM), &ref_blend);
    ctx.check(
        up_err == 0.0,
        &format!("nemo_ctc_interleave exact match (max={up_err:.2e})"),
    );
    ctx.check(
        bl_err == 0.0,
        &format!("nemo_ctc_residual_add exact match (max={bl_err:.2e})"),
    );

    const LROWS: usize = 7;
    let mut blogits = ctx.alloc(LROWS * VOCAB * core::mem::size_of::<f32>());
    let mut bgids = ctx.alloc(GATHER * core::mem::size_of::<u32>());
    let blogp = ctx.alloc(LROWS * GATHER * core::mem::size_of::<f32>());
    let bargmax = ctx.alloc(LROWS * core::mem::size_of::<u32>());

    for r in 0..LROWS {
        let row = &mut blogits.as_mut_slice::<f32>(LROWS * VOCAB)[r * VOCAB..(r + 1) * VOCAB];
        for v in row.iter_mut() {
            *v = ctx.randf() * 5.0;
        }
        // Plant a known tie on row 3 so lowest-index tie-breaking is checked.
        if r == 3 {
            row[1024] = 9.5;
            row[20_000] = 9.5;
        }
    }
    let gids_mut = bgids.as_mut_slice::<u32>(GATHER);
    for (j, g) in gids_mut[..GATHER - 1].iter_mut().enumerate() {
        *g = ((j * 617) % VOCAB) as u32;
    }
    gids_mut[GATHER - 1] = (VOCAB - 1) as u32;

    let lp = CtcLogSoftmaxParam {
        rows: LROWS as u32,
        vocab: VOCAB as u32,
        n_gather: GATHER as u32,
    };
    let k_lsm = ctx.kernel(c"nemo_ctc_log_softmax_gather");
    // SAFETY: All bound buffers match parameter sizes and stay alive past `gpu_sync`.
    unsafe {
        let mut cb = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cb, k_lsm);
        gpu_bind_buffer(&raw mut cb, 0, blogits.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 1, bgids.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 2, blogp.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cb, 3, bargmax.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cb,
            4,
            (&raw const lp).cast::<c_void>(),
            core::mem::size_of_val(&lp),
        );
        gpu_run_kernel(&raw mut cb, LROWS as u32, 1, 1, AUD_ROW_THREADS, 1, 1);
        gpu_commit(&raw mut cb);
        gpu_sync(ctx.gpu);
    }

    let logits = blogits.as_slice::<f32>(LROWS * VOCAB);
    let gids = bgids.as_slice::<u32>(GATHER);
    let got_argmax = bargmax.as_slice::<u32>(LROWS);
    let mut ref_lp = vec![0.0_f32; LROWS * GATHER];
    let mut argmax_ok = true;
    for r in 0..LROWS {
        let row = &logits[r * VOCAB..(r + 1) * VOCAB];
        let mut mx = f32::NEG_INFINITY;
        let mut best = 0_u32;
        for (v, &val) in row.iter().enumerate() {
            if val > mx {
                mx = val;
                best = v as u32;
            }
        }
        if got_argmax[r] != best {
            argmax_ok = false;
        }
        let sum = row
            .iter()
            .map(|&val| (f64::from(val) - f64::from(mx)).exp())
            .sum::<f64>();
        let lse = f64::from(mx) + sum.ln();
        for (j, &gid) in gids.iter().enumerate() {
            ref_lp[r * GATHER + j] = (f64::from(row[gid as usize]) - lse) as f32;
        }
    }
    let lp_err = max_diff(blogp.as_slice::<f32>(LROWS * GATHER), &ref_lp);
    ctx.check(
        argmax_ok && lp_err < TOL_F32,
        &format!(
            "nemo_ctc_log_softmax_gather matches CPU (argmax={}, max={lp_err:.2e})",
            u32::from(argmax_ok)
        ),
    );
}

/// Runs all Nemotron audio and CTC Metal kernel integration checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_nemotron_audio() {
    let mem = memory_new();
    let mut account = MemoryAccount::default();
    let mut slot = MemorySlot::default();
    // SAFETY: Initializes a fresh test memory account, slot, and Metal GPU instance.
    let gpu = unsafe {
        memory_account_init(
            mem,
            &raw mut account,
            c"nemotron_audio_test".as_ptr(),
            u64::MAX,
        );
        memory_slot_init(
            &raw mut slot,
            &raw mut account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"test".as_ptr(),
            None,
            ptr::null_mut(),
        );
        slot.automatic = 1;
        let mut len = 0usize;
        let src = kernel_library_source(&raw mut len);
        gpu_new(src, len)
    };

    let mut ctx = TestCtx {
        gpu,
        slot: &raw mut slot,
        rng_state: 0x5EED_1234_5678_9ABC,
        failures: 0,
    };

    test_layernorm(&mut ctx);
    test_mm_fp8(&mut ctx);
    test_mm_bf16(&mut ctx);
    test_qkv_and_attn(
        &mut ctx,
        &QkvAttnCase {
            heads: 10,
            head_dim: 128,
            half_rot: 32,
            qk_norm: true,
            label: "ASR 10x128 qk_norm half-RoPE",
        },
    );
    test_qkv_and_attn(
        &mut ctx,
        &QkvAttnCase {
            heads: 16,
            head_dim: 80,
            half_rot: 20,
            qk_norm: true,
            label: "CTC 16x80 qk_norm half-RoPE",
        },
    );
    test_qkv_and_attn(
        &mut ctx,
        &QkvAttnCase {
            heads: 8,
            head_dim: 64,
            half_rot: 32,
            qk_norm: false,
            label: "Diar 8x64 full-RoPE",
        },
    );
    test_diar_head_and_fuse(&mut ctx);
    test_ctc_kernels(&mut ctx);

    let failures = ctx.failures;
    // SAFETY: All GPU buffers have dropped; drain deferred frees and release accounting state.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_slot_remove(&raw mut slot);
        memory_free(mem);
    }
    assert_eq!(failures, 0, "nemotron_audio: {failures} check(s) failed");
}
