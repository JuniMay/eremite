//! GPU kernel integration tests for `core/kernels/inkling2_vision.metal`.

use core::f32::consts::FRAC_1_SQRT_2;
use core::ffi::{CStr, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use core::slice;

use eremite_core::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_alloc, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes,
    gpu_find_kernel, gpu_free, gpu_new, gpu_return_freed_memory, gpu_run_kernel, gpu_select_kernel,
    gpu_sync,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{Memory, MemorySlot, memory_free, memory_new, memory_shared};
use eremite_core::model::inkling2::vision::{
    INK2_VIS_DIM, INK2_VIS_HEAD_DIM, INK2_VIS_HEADS, INK2_VIS_POS_ENTRIES, INK2_VIS_ROPE_PAIRS,
    INK2_VIS_TAPS, inkling2_vision_bilinear_taps, inkling2_vision_rope_table,
};

/// Test sequence length covering CLS plus a 12x12 patch grid.
const TEST_SEQ: u32 = 145;
/// Sequence stride padded to a 64-row bidirectional attention tile multiple.
const TEST_PADDED: u32 = 192;
/// Threads per threadgroup for elementwise cast kernels.
const ELEM_THREADS: u32 = 256;
/// Threads per threadgroup for `ink2_vis_layernorm`.
const LN_THREADS: u32 = 256;
/// Threads per threadgroup along channel width for 2D pointwise kernels.
const GRID2D_THREADS: u32 = 64;
/// Threads per threadgroup for `ink2_vis_attend`.
const ATTN_THREADS: u32 = 128;
/// Query rows handled per `ink2_vis_attend` threadgroup.
const ATTN_Q_GROUP: u32 = 64;
/// Rounding tie constant for FP32-to-BF16 round-to-nearest-even conversion.
const BF16_HALF: u32 = 0x7fff;
/// Bitmask keeping the upper 16 BF16 bits in an IEEE-754 binary32 word.
const BF16_MASK: u32 = 0xffff_0000;
/// Bit shift between BF16 and the top half of an IEEE-754 binary32 word.
const BF16_SHIFT: u32 = 16;
/// Vision LayerNorm epsilon matching `config.json`.
const LN_EPS: f32 = 1e-5;
/// Max-error tolerance for FP32-exact kernel outputs.
const TOL_F32: f32 = 1e-4;
/// Max-error tolerance for BF16-rounded kernel outputs.
const TOL_BF16: f32 = 3e-2;
/// Reciprocal square root of two used by exact GELU.
const INV_SQRT2: f32 = FRAC_1_SQRT_2;

/// Patch grid height for the pointwise embedding test.
const EMBED_GRID_H: c_int = 2;
/// Patch grid width for the pointwise embedding test.
const EMBED_GRID_W: c_int = 4;
/// Patch count for the pointwise embedding test (`2 * 4 = 8`).
const EMBED_PATCHES: u32 = 8;
/// Patch grid side length for the 145-token RoPE and attention test.
const ATTN_GRID_SIDE: c_int = 12;
/// PRNG seed for pointwise and normalization test vectors.
const SEED_POINTWISE: u32 = 0x2468_ace1;
/// PRNG seed for RoPE and attention test vectors.
const SEED_ATTEND: u32 = 0x1357_2468;
/// Denominator mapping 16-bit unsigned draws into `[-1, 1]`.
const RNG_HALF_RANGE: f32 = 32767.5;

unsafe extern "C" {
    /// Standard C math single-precision error function from `libSystem`.
    fn erff(x: f32) -> f32;
}

/// Parameters matching `Ink2VisCastParam` in `core/kernels/inkling2_vision.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct CastParam {
    /// Element count for conversion.
    count: u32,
}

/// Parameters matching `Ink2VisEmbedParam` in `core/kernels/inkling2_vision.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct EmbedParam {
    /// Patch count excluding CLS.
    npatches: u32,
    /// Vision hidden width.
    dim: u32,
}

/// Parameters matching `Ink2VisLnParam` in `core/kernels/inkling2_vision.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct LnParam {
    /// Row width in floats.
    dim: u32,
    /// LayerNorm epsilon.
    eps: f32,
}

/// Parameters matching `Ink2VisBiasActParam` in `core/kernels/inkling2_vision.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct BiasActParam {
    /// Active row count.
    rows: u32,
    /// Row width in floats.
    dim: u32,
    /// Nonzero to add the bias vector.
    has_bias: u32,
    /// Nonzero to apply exact GELU.
    apply_gelu: u32,
}

/// Parameters matching `Ink2VisHeadsParam` in `core/kernels/inkling2_vision.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct HeadsParam {
    /// Sequence length including CLS.
    seq: u32,
    /// Padded head row stride.
    padded: u32,
}

/// Parameters matching `Ink2VisAttendParam` in `core/kernels/inkling2_vision.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct AttendParam {
    /// Sequence length including CLS.
    seq: u32,
    /// Padded head row stride.
    padded: u32,
}

/// Parameters matching `Ink2VisScaleAddParam` in `core/kernels/inkling2_vision.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ScaleAddParam {
    /// Active row count.
    rows: u32,
    /// Row width in floats.
    dim: u32,
}

/// Accumulates pass and fail check lines without stopping at the first failure.
struct Checks {
    /// Total failed assertions recorded in this test run.
    failures: usize,
}

impl Checks {
    /// Creates an empty failure counter.
    fn new() -> Self {
        Self { failures: 0 }
    }

    /// Prints an `ok` or `FAIL` line and counts failures.
    fn check(&mut self, ok: bool, what: &str) {
        let tag = if ok { "ok" } else { "FAIL" };
        println!("{tag}: {what}");
        if !ok {
            self.failures += 1;
        }
    }

    /// Checks a floating-point max-error threshold and prints the measured error.
    fn check_err(&mut self, label: &str, err: f32, tol: f32) {
        let msg = format!("{label} (max err {err:.6} < {tol:.6})");
        self.check(err < tol, &msg);
    }
}

/// Owned Metal device context and shared memory slot cleaned up on drop.
struct TestGpu {
    /// Memory accounting root owning `slot`.
    memory: *mut Memory,
    /// Shared memory slot counting test GPU allocations.
    slot: *mut MemorySlot,
    /// Live Metal GPU handle compiled from the embedded shader library.
    gpu: *mut Gpu,
}

impl TestGpu {
    /// Creates a memory controller, shared slot, and compiled Metal GPU handle.
    fn new() -> Self {
        let memory = memory_new();
        let mut len = 0usize;
        // SAFETY: `memory` is freshly allocated and `kernel_library_source` returns static bytes.
        let (slot, gpu) = unsafe {
            let slot = memory_shared(memory);
            let src = kernel_library_source(&raw mut len);
            let gpu = gpu_new(src, len);
            (slot, gpu)
        };
        Self { memory, slot, gpu }
    }
}

impl Drop for TestGpu {
    fn drop(&mut self) {
        // SAFETY: All `TestBuf` allocations drop before `TestGpu` in reverse declaration order.
        unsafe {
            gpu_sync(self.gpu);
            gpu_return_freed_memory(self.gpu);
            memory_free(self.memory);
        }
    }
}

/// Owned Metal GPU buffer freed automatically on drop.
struct TestBuf(Buf);

impl TestBuf {
    /// Allocates a required GPU buffer of `bytes` in `slot`.
    fn alloc(gpu: *mut Gpu, slot: *mut MemorySlot, bytes: usize) -> Self {
        // SAFETY: Caller supplies live `gpu` and `slot` handles.
        Self(unsafe { gpu_alloc(gpu, slot, bytes) })
    }

    /// Borrows the raw [`Buf`] descriptor for kernel binding.
    fn as_buf(&self) -> &Buf {
        &self.0
    }

    /// Views the mapped unified-memory buffer as `f32` elements.
    fn as_f32(&self) -> &[f32] {
        // SAFETY: Metal buffers are page-aligned and live for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<f32>(), self.0.size / size_of::<f32>()) }
    }

    /// Mutably views the mapped unified-memory buffer as `f32` elements.
    fn as_f32_mut(&mut self) -> &mut [f32] {
        // SAFETY: Metal buffers are page-aligned and exclusively borrowed for `&mut self`.
        unsafe {
            slice::from_raw_parts_mut(self.0.ptr.cast::<f32>(), self.0.size / size_of::<f32>())
        }
    }

    /// Views the mapped unified-memory buffer as `u16` elements.
    fn as_u16(&self) -> &[u16] {
        // SAFETY: Metal buffers are page-aligned and live for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<u16>(), self.0.size / size_of::<u16>()) }
    }

    /// Views the mapped unified-memory buffer as `u32` elements.
    fn as_u32(&self) -> &[u32] {
        // SAFETY: Metal buffers are page-aligned and live for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<u32>(), self.0.size / size_of::<u32>()) }
    }

    /// Mutably views the mapped unified-memory buffer as `u32` elements.
    fn as_u32_mut(&mut self) -> &mut [u32] {
        // SAFETY: Metal buffers are page-aligned and exclusively borrowed for `&mut self`.
        unsafe {
            slice::from_raw_parts_mut(self.0.ptr.cast::<u32>(), self.0.size / size_of::<u32>())
        }
    }
}

impl Drop for TestBuf {
    fn drop(&mut self) {
        if self.0.is_valid() {
            // SAFETY: Releases the owned Metal buffer and memory slot claim once.
            unsafe { gpu_free(&raw mut self.0) };
        }
    }
}

/// Resolves a compiled Metal kernel index by NUL-terminated name.
fn find_kernel(gpu: *mut Gpu, name: &'static CStr) -> c_int {
    // SAFETY: `gpu` is live and `name` is a static NUL-terminated string.
    unsafe { gpu_find_kernel(gpu, name.as_ptr()) }
}

/// Copies a parameter struct directly into argument slot `idx`.
fn bind_param<T: Copy>(cmd: &mut GpuCommandBuffer, idx: c_int, param: &T) {
    // SAFETY: `cmd` is an open command buffer and `param` holds `size_of::<T>()` valid bytes.
    unsafe {
        gpu_copy_bytes(
            cmd,
            idx,
            ptr::from_ref(param).cast::<c_void>(),
            size_of::<T>(),
        )
    };
}

/// Advances a deterministic xorshift32 PRNG state.
fn rng_next(s: &mut u32) -> u32 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    x
}

/// Draws a uniform float in `[-1, 1]`.
fn rng_f32(s: &mut u32) -> f32 {
    (rng_next(s) & 0xffff) as f32 / RNG_HALF_RANGE - 1.0
}

/// Rounds an FP32 value to BF16 ties-to-even precision in FP32.
fn bf_round(x: f32) -> f32 {
    let u = x.to_bits();
    let rounded = u
        .wrapping_add(BF16_HALF)
        .wrapping_add((u >> BF16_SHIFT) & 1)
        & BF16_MASK;
    f32::from_bits(rounded)
}

/// Decodes one 16-bit BF16 code to FP32.
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << BF16_SHIFT)
}

/// Tests BF16/FP32 conversion, embed assembly, LayerNorm, bias+GELU, and LayerScale add.
fn test_pointwise_and_norm(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_to_f32 = find_kernel(gpu, c"ink2_vis_bf16_to_f32");
    let k_to_bf16 = find_kernel(gpu, c"ink2_vis_f32_to_bf16");
    let k_embed = find_kernel(gpu, c"ink2_vis_embed_assemble");
    let k_ln = find_kernel(gpu, c"ink2_vis_layernorm");
    let k_act = find_kernel(gpu, c"ink2_vis_bias_act");
    let k_ls = find_kernel(gpu, c"ink2_vis_layerscale_add");

    let mut rng = SEED_POINTWISE;
    let np = EMBED_PATCHES;
    let seq = 1 + np;
    let dim = INK2_VIS_DIM as u32;
    let np_us = np as usize;
    let seq_us = seq as usize;
    let dim_us = dim as usize;
    let pos_entries = INK2_VIS_POS_ENTRIES as usize;
    let taps = INK2_VIS_TAPS as usize;

    let mut patch_emb = TestBuf::alloc(gpu, slot, np_us * dim_us * size_of::<f32>());
    let mut pos_table = TestBuf::alloc(gpu, slot, pos_entries * dim_us * size_of::<f32>());
    let mut cls_emb = TestBuf::alloc(gpu, slot, dim_us * size_of::<f32>());
    let mut cls_pos = TestBuf::alloc(gpu, slot, dim_us * size_of::<f32>());
    let mut pos_idx = TestBuf::alloc(gpu, slot, np_us * taps * size_of::<u32>());
    let mut pos_w = TestBuf::alloc(gpu, slot, np_us * taps * size_of::<f32>());
    let seq_out = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<f32>());
    let mut ln_w = TestBuf::alloc(gpu, slot, dim_us * size_of::<f32>());
    let mut ln_b = TestBuf::alloc(gpu, slot, dim_us * size_of::<f32>());
    let ln_out = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<f32>());
    let mut act_buf = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<f32>());
    let mut bias = TestBuf::alloc(gpu, slot, dim_us * size_of::<f32>());
    let mut gamma = TestBuf::alloc(gpu, slot, dim_us * size_of::<f32>());
    let mut ls_x = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<f32>());
    let bf_tmp = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<u16>());
    let f32_rt = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<f32>());

    for v in patch_emb.as_f32_mut() {
        *v = bf_round(rng_f32(&mut rng));
    }
    for v in pos_table.as_f32_mut() {
        *v = bf_round(rng_f32(&mut rng) * 0.25);
    }
    {
        let ce = cls_emb.as_f32_mut();
        let cp = cls_pos.as_f32_mut();
        let lw = ln_w.as_f32_mut();
        let lb = ln_b.as_f32_mut();
        let bp = bias.as_f32_mut();
        let gp = gamma.as_f32_mut();
        for d in 0..dim_us {
            ce[d] = bf_round(rng_f32(&mut rng));
            cp[d] = bf_round(rng_f32(&mut rng));
            lw[d] = bf_round(0.8 + 0.4 * rng_f32(&mut rng));
            lb[d] = bf_round(rng_f32(&mut rng) * 0.2);
            bp[d] = bf_round(rng_f32(&mut rng) * 0.3);
            gp[d] = bf_round(0.1 + 0.2 * rng_f32(&mut rng).abs());
        }
    }
    // SAFETY: `pos_idx` and `pos_w` are sized for `2 * 4 * INK2_VIS_TAPS` elements.
    unsafe {
        inkling2_vision_bilinear_taps(
            EMBED_GRID_H,
            EMBED_GRID_W,
            pos_idx.as_u32_mut().as_mut_ptr(),
            pos_w.as_f32_mut().as_mut_ptr(),
        );
    }
    {
        let lxp = ls_x.as_f32_mut();
        let ap = act_buf.as_f32_mut();
        for i in 0..(seq_us * dim_us) {
            lxp[i] = bf_round(rng_f32(&mut rng));
            ap[i] = bf_round(rng_f32(&mut rng) * 2.0);
        }
    }
    let lxp_orig = ls_x.as_f32().to_vec();
    let ap_orig = act_buf.as_f32().to_vec();

    let ep = EmbedParam { npatches: np, dim };
    let lp = LnParam { dim, eps: LN_EPS };
    let bap = BiasActParam {
        rows: seq,
        dim,
        has_bias: 1,
        apply_gelu: 1,
    };
    let sap = ScaleAddParam { rows: seq, dim };
    let cap = CastParam { count: seq * dim };

    // SAFETY: All bound buffers are live and sized for their respective dispatches.
    let mut cmd = unsafe { gpu_begin(gpu) };
    // SAFETY: Dispatches all six vision kernels on valid buffers, then commits and waits.
    unsafe {
        gpu_select_kernel(&raw mut cmd, k_embed);
        gpu_bind_buffer(&raw mut cmd, 0, patch_emb.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, pos_table.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, cls_emb.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, cls_pos.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, pos_idx.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, pos_w.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 6, seq_out.as_buf(), 0);
    }
    bind_param(&mut cmd, 7, &ep);
    // SAFETY: Dispatches `ink2_vis_embed_assemble` and binds `ink2_vis_layernorm`.
    unsafe {
        gpu_run_kernel(
            &raw mut cmd,
            dim / GRID2D_THREADS,
            seq,
            1,
            GRID2D_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_ln);
        gpu_bind_buffer(&raw mut cmd, 0, seq_out.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, ln_w.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, ln_b.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, ln_out.as_buf(), 0);
    }
    bind_param(&mut cmd, 4, &lp);
    // SAFETY: Dispatches `ink2_vis_layernorm` and binds `ink2_vis_bias_act`.
    unsafe {
        gpu_run_kernel(&raw mut cmd, seq, 1, 1, LN_THREADS, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_act);
        gpu_bind_buffer(&raw mut cmd, 0, act_buf.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, bias.as_buf(), 0);
    }
    bind_param(&mut cmd, 2, &bap);
    // SAFETY: Dispatches `ink2_vis_bias_act` and binds `ink2_vis_layerscale_add`.
    unsafe {
        gpu_run_kernel(
            &raw mut cmd,
            dim / GRID2D_THREADS,
            seq,
            1,
            GRID2D_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_ls);
        gpu_bind_buffer(&raw mut cmd, 0, ls_x.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, ln_out.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, bias.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, gamma.as_buf(), 0);
    }
    bind_param(&mut cmd, 4, &sap);
    // SAFETY: Dispatches `ink2_vis_layerscale_add` and binds `ink2_vis_f32_to_bf16`.
    unsafe {
        gpu_run_kernel(
            &raw mut cmd,
            dim / GRID2D_THREADS,
            seq,
            1,
            GRID2D_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_to_bf16);
        gpu_bind_buffer(&raw mut cmd, 0, ls_x.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, bf_tmp.as_buf(), 0);
    }
    bind_param(&mut cmd, 2, &cap);
    // SAFETY: Dispatches `ink2_vis_f32_to_bf16` and binds `ink2_vis_bf16_to_f32`.
    unsafe {
        gpu_run_kernel(
            &raw mut cmd,
            cap.count.div_ceil(ELEM_THREADS),
            1,
            1,
            ELEM_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_to_f32);
        gpu_bind_buffer(&raw mut cmd, 0, bf_tmp.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, f32_rt.as_buf(), 0);
    }
    bind_param(&mut cmd, 2, &cap);
    // SAFETY: Dispatches `ink2_vis_bf16_to_f32`, commits the command buffer, and syncs GPU.
    unsafe {
        gpu_run_kernel(
            &raw mut cmd,
            cap.count.div_ceil(ELEM_THREADS),
            1,
            1,
            ELEM_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);
    }

    let pe = patch_emb.as_f32();
    let pt = pos_table.as_f32();
    let ce = cls_emb.as_f32();
    let cp = cls_pos.as_f32();
    let lw = ln_w.as_f32();
    let lb = ln_b.as_f32();
    let bp = bias.as_f32();
    let gp = gamma.as_f32();
    let lxp = ls_x.as_f32();
    let ap = act_buf.as_f32();
    let so = seq_out.as_f32();
    let pip = pos_idx.as_u32();
    let pwp = pos_w.as_f32();

    let mut emb_err = 0.0f32;
    for d in 0..dim_us {
        emb_err = emb_err.max((so[d] - bf_round(ce[d] + cp[d])).abs());
    }
    for p in 0..np_us {
        for d in 0..dim_us {
            let mut pos = 0.0f32;
            for tap in 0..taps {
                let idx = pip[p * taps + tap] as usize;
                pos += pt[idx * dim_us + d] * pwp[p * taps + tap];
            }
            let expected = bf_round(pe[p * dim_us + d] + bf_round(pos));
            emb_err = emb_err.max((so[(p + 1) * dim_us + d] - expected).abs());
        }
    }
    checks.check_err("ink2_vis_embed_assemble", emb_err, TOL_F32);

    let lo = ln_out.as_f32();
    let rt = f32_rt.as_f32();
    let mut ln_err = 0.0f32;
    let mut act_err = 0.0f32;
    let mut ls_err = 0.0f32;
    let mut rt_err = 0.0f32;
    for r in 0..seq_us {
        let row_base = r * dim_us;
        let mut sum = 0.0f64;
        for &val in &so[row_base..(row_base + dim_us)] {
            sum += f64::from(val);
        }
        let mean = (sum / dim as f64) as f32;
        let mut vsum = 0.0f64;
        for &val in &so[row_base..(row_base + dim_us)] {
            let diff = f64::from(val - mean);
            vsum += diff * diff;
        }
        let inv = 1.0f32 / ((vsum / dim as f64) as f32 + LN_EPS).sqrt();
        for d in 0..dim_us {
            let idx = row_base + d;
            let ln_ref = bf_round((so[idx] - mean) * inv * lw[d] + lb[d]);
            ln_err = ln_err.max((lo[idx] - ln_ref).abs());

            let v_act = bf_round(ap_orig[idx] + bp[d]);
            // SAFETY: Pure math function call with finite `f32` argument.
            let erf_v = unsafe { erff(v_act * INV_SQRT2) };
            let g_ref = bf_round(0.5 * v_act * (1.0 + erf_v));
            act_err = act_err.max((ap[idx] - g_ref).abs());

            let ls_ref = bf_round(lxp_orig[idx] + bf_round(gp[d] * bf_round(lo[idx] + bp[d])));
            ls_err = ls_err.max((lxp[idx] - ls_ref).abs());
            rt_err = rt_err.max((rt[idx] - lxp[idx]).abs());
        }
    }
    checks.check_err("ink2_vis_layernorm", ln_err, TOL_BF16);
    checks.check_err("ink2_vis_bias_act (exact GELU)", act_err, TOL_BF16);
    checks.check_err("ink2_vis_layerscale_add", ls_err, TOL_F32);
    checks.check_err("ink2_vis_f32_to_bf16 + bf16_to_f32", rt_err, TOL_F32);
}

/// Tests `ink2_vis_heads_rope` and `ink2_vis_attend` bidirectional FlashAttention.
fn test_rope_and_attend(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_heads = find_kernel(gpu, c"ink2_vis_heads_rope");
    let k_attend = find_kernel(gpu, c"ink2_vis_attend");

    let mut rng = SEED_ATTEND;
    let seq = TEST_SEQ;
    let padded = TEST_PADDED;
    let dim = INK2_VIS_DIM as u32;
    let heads = INK2_VIS_HEADS as usize;
    let head_dim = INK2_VIS_HEAD_DIM as usize;
    let rope_pairs = INK2_VIS_ROPE_PAIRS as usize;
    let seq_us = seq as usize;
    let padded_us = padded as usize;
    let dim_us = dim as usize;

    let mut q = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<f32>());
    let mut k = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<f32>());
    let mut v = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<f32>());
    let mut qb = TestBuf::alloc(gpu, slot, dim_us * size_of::<f32>());
    let mut kb = TestBuf::alloc(gpu, slot, dim_us * size_of::<f32>());
    let mut vb = TestBuf::alloc(gpu, slot, dim_us * size_of::<f32>());
    let mut cs = TestBuf::alloc(gpu, slot, seq_us * rope_pairs * 2 * size_of::<f32>());
    let head_bytes = heads * padded_us * head_dim * size_of::<u16>();
    let qh = TestBuf::alloc(gpu, slot, head_bytes);
    let kh = TestBuf::alloc(gpu, slot, head_bytes);
    let vh = TestBuf::alloc(gpu, slot, head_bytes);
    let out = TestBuf::alloc(gpu, slot, seq_us * dim_us * size_of::<f32>());

    {
        let qp = q.as_f32_mut();
        let kp = k.as_f32_mut();
        let vp = v.as_f32_mut();
        for i in 0..(seq_us * dim_us) {
            qp[i] = bf_round(rng_f32(&mut rng) * 0.5);
            kp[i] = bf_round(rng_f32(&mut rng) * 0.5);
            vp[i] = bf_round(rng_f32(&mut rng) * 0.5);
        }
    }
    {
        let qbp = qb.as_f32_mut();
        let kbp = kb.as_f32_mut();
        let vbp = vb.as_f32_mut();
        for d in 0..dim_us {
            qbp[d] = bf_round(rng_f32(&mut rng) * 0.1);
            kbp[d] = bf_round(rng_f32(&mut rng) * 0.1);
            vbp[d] = bf_round(rng_f32(&mut rng) * 0.1);
        }
    }
    // 145 = 1 + 12 * 12 patches, spanning three 64-row attention tiles.
    // SAFETY: `cs` is sized for `(1 + 12 * 12) * INK2_VIS_ROPE_PAIRS * 2` floats.
    unsafe {
        inkling2_vision_rope_table(ATTN_GRID_SIDE, ATTN_GRID_SIDE, cs.as_f32_mut().as_mut_ptr());
    }

    let hp = HeadsParam { seq, padded };
    let ap = AttendParam { seq, padded };
    // SAFETY: Opens a command buffer and binds live buffers for `ink2_vis_heads_rope`.
    let mut cmd = unsafe { gpu_begin(gpu) };
    // SAFETY: Buffer indices match `ink2_vis_heads_rope`.
    unsafe {
        gpu_select_kernel(&raw mut cmd, k_heads);
        gpu_bind_buffer(&raw mut cmd, 0, q.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, k.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, v.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, qb.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, kb.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, vb.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 6, cs.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 7, qh.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 8, kh.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 9, vh.as_buf(), 0);
    }
    bind_param(&mut cmd, 10, &hp);
    // SAFETY: Runs `ink2_vis_heads_rope` and binds live buffers for `ink2_vis_attend`.
    unsafe {
        gpu_run_kernel(
            &raw mut cmd,
            INK2_VIS_HEADS as u32,
            padded,
            1,
            INK2_VIS_ROPE_PAIRS as u32,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_attend);
        gpu_bind_buffer(&raw mut cmd, 0, qh.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, kh.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, vh.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, out.as_buf(), 0);
    }
    bind_param(&mut cmd, 4, &ap);
    // SAFETY: Runs `ink2_vis_attend`, commits the command buffer, and waits for completion.
    unsafe {
        gpu_run_kernel(
            &raw mut cmd,
            seq.div_ceil(ATTN_Q_GROUP) * INK2_VIS_HEADS as u32,
            1,
            1,
            ATTN_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);
    }

    let qp = q.as_f32();
    let qbp = qb.as_f32();
    let qhp = qh.as_u16();
    let khp = kh.as_u16();
    let vhp = vh.as_u16();
    let csp = cs.as_f32();
    let op = out.as_f32();
    let mut rope_err = 0.0f32;
    let mut attn_err = 0.0f32;
    let scale = 1.0f32 / (INK2_VIS_HEAD_DIM as f32).sqrt();
    let mut scores = [0.0f32; TEST_SEQ as usize];

    for h in 0..heads {
        for r in 0..seq_us {
            for pair in 0..rope_pairs {
                let d0 = h * head_dim + pair * 2;
                let q0 = bf_round(qp[r * dim_us + d0] + qbp[d0]);
                let q1 = bf_round(qp[r * dim_us + d0 + 1] + qbp[d0 + 1]);
                let c = csp[(r * rope_pairs + pair) * 2];
                let s = csp[(r * rope_pairs + pair) * 2 + 1];
                let off = (h * padded_us + r) * head_dim + pair * 2;
                rope_err = rope_err.max((bf16_to_f32(qhp[off]) - bf_round(q0 * c - q1 * s)).abs());
                rope_err =
                    rope_err.max((bf16_to_f32(qhp[off + 1]) - bf_round(q1 * c + q0 * s)).abs());
            }
            let mut mx = f32::NEG_INFINITY;
            let qb_off = (h * padded_us + r) * head_dim;
            for (j, score) in scores.iter_mut().enumerate() {
                let kb_off = (h * padded_us + j) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += bf16_to_f32(qhp[qb_off + d]) * bf16_to_f32(khp[kb_off + d]);
                }
                let val = dot * scale;
                *score = val;
                if val > mx {
                    mx = val;
                }
            }
            let mut sum = 0.0f32;
            for score in &mut scores {
                *score = (*score - mx).exp();
                sum += *score;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (j, &score) in scores.iter().enumerate() {
                    let vb_off = (h * padded_us + j) * head_dim;
                    acc += score * bf16_to_f32(vhp[vb_off + d]);
                }
                let expected = bf_round(acc / sum);
                let got = op[r * dim_us + h * head_dim + d];
                attn_err = attn_err.max((got - expected).abs());
            }
        }
    }
    checks.check_err("ink2_vis_heads_rope", rope_err, TOL_F32);
    checks.check_err(
        "ink2_vis_attend bidirectional FlashAttention",
        attn_err,
        TOL_BF16,
    );
}

/// Runs all Inkling-2-Mini vision Metal kernel checks against CPU references.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_inkling2_vision() {
    let ctx = TestGpu::new();
    let mut checks = Checks::new();
    test_pointwise_and_norm(ctx.gpu, ctx.slot, &mut checks);
    test_rope_and_attend(ctx.gpu, ctx.slot, &mut checks);
    assert_eq!(
        checks.failures, 0,
        "{} vision GPU check(s) failed",
        checks.failures
    );
}
