//! Vision encoder (32-layer ViT backbone plus two-layer GELU aligner) and kernel
//! bandwidth benchmark suite for DeepSeek V4.1 Flash.

use core::f64::consts::SQRT_2;
use core::ffi::{c_double, c_int, c_void};
use core::mem::size_of;
use core::ptr;

use crate::base::{die_msg, monotonic_seconds};
use crate::engine::expert_store::{FileSpan, expert_store_read_and_wait};
use crate::engine::media::{Media, media_span_length};
use crate::engine::weights::{
    weight_group_add_padded, weight_group_load, weight_group_new, weight_group_required_bytes,
    weight_group_slot,
};
use crate::gpu::{Buf, GpuCommandBuffer, gpu_times};
use crate::memory::{MemoryAdmission, memory_admit, memory_host_alloc_required, memory_pin};
use crate::platform::threads::ThreadsPriority;

use super::image::image_rope;
use super::kernels::{
    AttendOneArgs, HcMixArgs, LinearArgs, RoutedRowsArgs, attend_one, hc_mix, head_out, linear,
    quant, routed_rows,
};
use super::ops;
use super::state::{
    AO, CAND, HS, K_cand_topk, K_index_topk, K_vit_add, K_vit_attn, K_vit_bias, K_vit_heads,
    K_vit_norm, K_vit_rope, K_vit_swiglu, K_vit_unfold, MA, MF, O, OA, Q, QRQ, RT, SC, SEL, SHH, X,
    XQ, active, checkpoint, core_weights, cs_comp, ds_opt, event, expert_span, expert_spans,
    experts_store, get_tensor, gpu, head_q6, held_release, image_markers, imgs, keep_clock,
    layer_ptr, load_lin, load_vec, logits, model_commit, model_sync, model_wait_signal, nimgs, opt,
    resident_alloc, ring_rows, state_prepare_write, vision_weights, vit, weight_group,
    work_buffer_ptrs, work_bytes, work_capacity, work_slot,
};
use super::types::{
    AHEAD, Att, Batch, CAND_TOP, DIM, EXPERTS, INFLIGHT, IndexParams, LAYERS, Layer, Lin, MB, TOPK,
    VIT_K, VIT_LAYERS, VOCAB, VitBlock, Win, to_weight_tensor,
};

/// ViT hidden channel width per patch token.
const VIT_DIM: u32 = 1024;
/// ViT fused QKV projection width (`3 * VIT_DIM`).
const VIT_QKV_DIM: u32 = 3072;
/// ViT attention head count (`VIT_DIM / 64`).
const VIT_HEADS: u32 = 16;
/// ViT SwiGLU gate+up projection width.
const VIT_MLP_UP: u32 = 5632;
/// ViT SwiGLU hidden width (`VIT_MLP_UP / 2`).
const VIT_MLP_HIDDEN: u32 = 2816;
/// ViT spatial-merge unfold width (`9 * VIT_DIM`).
const VIT_UNFOLD_DIM: u32 = 9216;
/// ViT RoPE table floats per patch token.
const VIT_ROPE_FLOATS: usize = 64;
/// ViT attention tile height in patches.
const VIT_ATTN_TILE: u32 = 64;
/// ViT `vit_heads` vector column width (`VIT_QKV_DIM / 4`).
const VIT_HEADS_COLS: u32 = 768;
/// BF16 rounding bias added before ties-to-even bit (`0x7fff`).
const BF16_ROUND_BIAS: u32 = 0x7fff;
/// Mask clearing the lower 16 mantissa bits of an IEEE-754 float for BF16.
const BF16_HIGH_MASK: u32 = 0xffff_0000;
/// Bit shift positioning a BF16 word in the high half of an FP32 word.
const BF16_SHIFT: u32 = 16;
/// Threads per group for elementwise ViT kernels.
const VIT_TG_THREADS: u32 = 256;
/// Bytes per FP32 scalar.
const F32_BYTES: usize = size_of::<f32>();
/// Bytes per BF16 scalar.
const BF16_BYTES: usize = size_of::<u16>();
/// Number of timing rounds in [`timed`] (one warm-up plus three measured rounds).
const BENCH_ROUNDS: usize = 4;
/// Prompt row count used in the dense matrix bandwidth benchmark.
const BENCH_MM_ROWS: c_int = 1024;
/// Number of layers preloaded for the 6-expert decode bandwidth benchmark.
const BENCH_EXPERT_LAYERS: c_int = 8;
/// Repetitions for small-kernel and expert bandwidth measurements.
const BENCH_SMALL_REPS: c_int = 40;
/// Repetitions for CPU-GPU shared-event round-trip timing.
const BENCH_SIGNAL_REPS: usize = 200;
/// Knuth multiplicative hash constant for deterministic benchmark input fill.
const BENCH_HASH_MULT: u32 = 2_654_435_761;
/// Number of scores tested in the `index_topk` benchmark check.
const BENCH_TOPK_SCORES: usize = 3000;
/// Number of scores tested in the `cand_topk` benchmark check.
const BENCH_CAND_SCORES: usize = 40_000;
/// Selected index count verified in benchmark top-k checks.
const BENCH_TOPK_KEEP: usize = 512;
/// Position queried in the synthetic single-row attention benchmark.
const BENCH_ATTEND_POS: u32 = 1000;
/// Number of bytes per `Q6_K` GGUF block (`210` bytes per `256` weights).
const Q6_K_BYTES_PER_ELEM: f64 = 210.0 / 256.0;
/// Idle gap length in milliseconds for GPU clock-keeper benchmark modes.
const BENCH_IDLE_GAP_MS: c_int = 3;
/// Spin duration in seconds passed to `keep_clock` during the kept-busy mode.
const BENCH_KEEP_CLOCK_S: f64 = 2.8e-3;
/// Number of `wq_a` projections per iteration in the idle-gap benchmark.
const BENCH_IDLE_MATS: c_int = 6;
/// Layer index benchmarked in the single-row attention and HC mix microbenchmarks.
const BENCH_LAYER_IDX: c_int = 5;
/// Ratio-2 KV source layer referenced by `bench_attend`.
const BENCH_KV_SRC_LAYER: c_int = 2;
/// Layer index used in the 4-row verification equality check.
const BENCH_VERIFY_LAYER: c_int = 3;
/// Number of rows compared in the verification equality check.
const BENCH_VERIFY_ROWS: c_int = 4;
/// Total tokens prepared in `active` before `bench_attend`.
const BENCH_ATTEND_PREPARE: c_int = 1025;
/// Number of routing table index-header bytes preceding weights in `RT`.
const RT_WEIGHT_BYTE_OFF: usize = 32;

unsafe extern "C" {
    /// Standard C math double-precision error function from `libSystem`.
    fn erf(x: c_double) -> c_double;
}

/// Selector returning a raw pointer to one linear matrix inside a backbone [`Layer`].
type LayerMat = unsafe fn(*const Layer) -> *const Lin;

/// Returns a pointer to `(*y).wq_a`.
unsafe fn sel_wq_a(y: *const Layer) -> *const Lin {
    // SAFETY: Caller supplies a live `Layer` pointer.
    unsafe { &raw const (*y).wq_a }
}
/// Returns a pointer to `(*y).wq_b`.
unsafe fn sel_wq_b(y: *const Layer) -> *const Lin {
    // SAFETY: Caller supplies a live `Layer` pointer.
    unsafe { &raw const (*y).wq_b }
}
/// Returns a pointer to `(*y).wkv`.
unsafe fn sel_wkv(y: *const Layer) -> *const Lin {
    // SAFETY: Caller supplies a live `Layer` pointer.
    unsafe { &raw const (*y).wkv }
}
/// Returns a pointer to `(*y).wo_a`.
unsafe fn sel_wo_a(y: *const Layer) -> *const Lin {
    // SAFETY: Caller supplies a live `Layer` pointer.
    unsafe { &raw const (*y).wo_a }
}
/// Returns a pointer to `(*y).wo_b`.
unsafe fn sel_wo_b(y: *const Layer) -> *const Lin {
    // SAFETY: Caller supplies a live `Layer` pointer.
    unsafe { &raw const (*y).wo_b }
}
/// Returns a pointer to `(*y).sh1`.
unsafe fn sel_sh1(y: *const Layer) -> *const Lin {
    // SAFETY: Caller supplies a live `Layer` pointer.
    unsafe { &raw const (*y).sh1 }
}
/// Returns a pointer to `(*y).sh2`.
unsafe fn sel_sh2(y: *const Layer) -> *const Lin {
    // SAFETY: Caller supplies a live `Layer` pointer.
    unsafe { &raw const (*y).sh2 }
}
/// Returns a pointer to `(*y).gate`.
unsafe fn sel_gate(y: *const Layer) -> *const Lin {
    // SAFETY: Caller supplies a live `Layer` pointer.
    unsafe { &raw const (*y).gate }
}

/// Registers the ViT backbone and aligner weight descriptors on first image encode.
unsafe fn vit_prepare() {
    // SAFETY: Single engine thread registers descriptors into `vision_weights`.
    unsafe {
        if vit.loaded != 0 {
            return;
        }
        vision_weights = weight_group_new(
            gpu,
            (*work_slot).account,
            c"DeepSeek vision weights".as_ptr(),
        );
        weight_group = vision_weights;
        let patch_t = get_tensor(checkpoint, "vision.patch_embed.proj.weight");
        vit.patch = Lin {
            n: VIT_DIM as c_int,
            k: VIT_K,
            ..Lin::zeroed()
        };
        weight_group_add_padded(
            vision_weights,
            &raw mut vit.patch.w,
            to_weight_tensor(patch_t),
            VIT_K,
        );
        load_vec(
            &raw mut vit.patch_b,
            get_tensor(checkpoint, "vision.patch_embed.proj.bias"),
        );
        let blocks = (&raw mut vit.b).cast::<VitBlock>();
        for l in 0..VIT_LAYERS {
            let b = blocks.add(l);
            load_lin(&raw mut (*b).qkv, &format!("vision.blocks.{l}.attn.wqkv"));
            load_lin(&raw mut (*b).o, &format!("vision.blocks.{l}.attn.wo"));
            load_lin(&raw mut (*b).w1, &format!("vision.blocks.{l}.mlp.w1"));
            load_lin(&raw mut (*b).w2, &format!("vision.blocks.{l}.mlp.w2"));
            load_vec(
                &raw mut (*b).b_qkv,
                get_tensor(checkpoint, &format!("vision.blocks.{l}.attn.wqkv.bias")),
            );
            load_vec(
                &raw mut (*b).b_o,
                get_tensor(checkpoint, &format!("vision.blocks.{l}.attn.wo.bias")),
            );
            load_vec(
                &raw mut (*b).norm1,
                get_tensor(checkpoint, &format!("vision.blocks.{l}.norm1.weight")),
            );
            load_vec(
                &raw mut (*b).norm2,
                get_tensor(checkpoint, &format!("vision.blocks.{l}.norm2.weight")),
            );
        }
        load_vec(
            &raw mut vit.norm,
            get_tensor(checkpoint, "vision.norm.weight"),
        );
        load_lin(&raw mut vit.a1, "aligner.w1");
        load_vec(&raw mut vit.a1_b, get_tensor(checkpoint, "aligner.w1.bias"));
        load_lin(&raw mut vit.a2, "aligner.w2");
        load_vec(&raw mut vit.a2_b, get_tensor(checkpoint, "aligner.w2.bias"));
        vit.loaded = 1;
        weight_group = core_weights;
    }
}

/// Computes `y = x W^T` for `m` ViT rows, adding and BF16-rounding `bias` when non-null.
unsafe fn vit_linear(
    c: *mut GpuCommandBuffer,
    w: *const Lin,
    m: u32,
    x: *const Buf,
    lda: u32,
    y: *const Buf,
    bias: *const Buf,
) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let n = (*w).n as u32;
        linear(
            c,
            LinearArgs {
                w,
                m: m as c_int,
                input: x,
                in_off: 0,
                lda,
                out: y,
                out_off: 0,
                ldy: n,
                round: c_int::from(bias.is_null()),
            },
        );
        if bias.is_null() {
            return;
        }
        ops::gpu_select_kernel(c, K_vit_bias);
        ops::gpu_bind_buffer(c, 0, y, 0);
        ops::gpu_bind_buffer(c, 1, bias, 0);
        ops::gpu_copy_bytes(c, 2, (&raw const n).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(c, [n / VIT_TG_THREADS, m, 1], [VIT_TG_THREADS, 1, 1]);
    }
}

/// Applies ViT layer normalization with weight `w` to `m` rows from `x` into `y`.
unsafe fn vit_norm(c: *mut GpuCommandBuffer, x: *const Buf, w: *const Buf, y: *const Buf, m: u32) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        ops::gpu_select_kernel(c, K_vit_norm);
        ops::gpu_bind_buffer(c, 0, x, 0);
        ops::gpu_bind_buffer(c, 1, w, 0);
        ops::gpu_bind_buffer(c, 2, y, 0);
        ops::gpu_run_kernel(c, [m, 1, 1], [VIT_TG_THREADS, 1, 1]);
    }
}

/// Adds `m` residual rows of width `VIT_DIM` from `y` into `x` with BF16 rounding.
unsafe fn vit_add(c: *mut GpuCommandBuffer, x: *const Buf, y: *const Buf, m: u32) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        ops::gpu_select_kernel(c, K_vit_add);
        ops::gpu_bind_buffer(c, 0, x, 0);
        ops::gpu_bind_buffer(c, 1, y, 0);
        ops::gpu_run_kernel(
            c,
            [m * VIT_DIM / VIT_TG_THREADS, 1, 1],
            [VIT_TG_THREADS, 1, 1],
        );
    }
}

/// Rounds an FP32 value to BF16 precision using round-to-nearest-even.
#[inline(always)]
fn bf_cpu(f: f32) -> f32 {
    let u = f.to_bits();
    let rounded = u
        .wrapping_add(BF16_ROUND_BIAS)
        .wrapping_add((u >> BF16_SHIFT) & 1)
        & BF16_HIGH_MASK;
    f32::from_bits(rounded)
}

/// Worker applying exact double-precision `erf` GELU then BF16 rounding to aligner row `r`.
unsafe fn vit_gelu_row(ctx: *mut c_void, r: usize) {
    // SAFETY: Each parallel worker updates its own disjoint `DIM`-float row `r`.
    unsafe {
        let g = ctx.cast::<f32>().add(r * (DIM as usize));
        for i in 0..DIM as usize {
            let v = f64::from(*g.add(i));
            let gelu = 0.5 * v * (1.0 + erf(v / SQRT_2));
            *g.add(i) = bf_cpu(gelu as f32);
        }
    }
}

/// Encodes prepared BF16 image patches in `im` into `im->rows` using ViT and the aligner.
///
/// Returns `1` on success (or if already encoded), or `0` if memory admission refused the job.
///
/// # Safety
/// `deepseek_load` must have succeeded and `im` must point to a valid [`Media`] initialized
/// by `image_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deepseek_encode_image(im: *mut Media) -> c_int {
    // SAFETY: Single engine thread admits memory, pins vision weights, and runs ViT blocks.
    unsafe {
        if !(*im).rows.is_null() {
            return 1;
        }
        vit_prepare();
        let n = ((*im).vh * (*im).vw) as u32;
        let tokens = ((*im).th * (*im).tw) as u32;
        let np = n.next_multiple_of(VIT_ATTN_TILE);
        let dims = [n, np];
        let work = work_slot;
        let weights = weight_group_slot(vision_weights);
        let mut old_layer = 0u64;
        for b in work_buffer_ptrs() {
            old_layer += (*b).allocated as u64;
        }
        let nu = n as usize;
        let npu = np as usize;
        let tu = tokens as usize;
        let sizes = [
            nu * (VIT_K as usize) * F32_BYTES,
            nu * VIT_ROPE_FLOATS * F32_BYTES,
            nu * (VIT_DIM as usize) * F32_BYTES,
            nu * (VIT_DIM as usize) * F32_BYTES,
            nu * (VIT_DIM as usize) * F32_BYTES,
            nu * (VIT_QKV_DIM as usize) * F32_BYTES,
            npu * (VIT_QKV_DIM as usize) * BF16_BYTES,
            nu * (VIT_MLP_UP as usize) * F32_BYTES,
            nu * (VIT_MLP_HIDDEN as usize) * F32_BYTES,
            tu * (VIT_UNFOLD_DIM as usize) * F32_BYTES,
            tu * (DIM as usize) * F32_BYTES,
            tu * (DIM as usize) * F32_BYTES,
        ];
        let mut temporary = (tu * (DIM as usize) * BF16_BYTES) as u64;
        for sz in sizes {
            temporary += ops::gpu_round_up_to_pages(sz) as u64;
        }
        let entries = [work, weights];
        let bytes = [
            (*work).payload - old_layer + work_bytes(MB) + temporary,
            weight_group_required_bytes(vision_weights),
        ];
        if memory_admit(
            entries.as_ptr(),
            bytes.as_ptr(),
            entries.len(),
            MemoryAdmission::Required,
        ) == 0
        {
            return 0;
        }
        memory_pin(weights, 1);
        work_capacity(MB);
        let _ = weight_group_load(vision_weights);
        (*im).rows =
            memory_host_alloc_required(work_slot, tu * (DIM as usize) * BF16_BYTES).cast::<u16>();
        (*im).memory = work_slot;

        let mut px = resident_alloc(sizes[0]);
        let mut cs = resident_alloc(sizes[1]);
        let px_words = px.ptr.cast::<u32>();
        for i in 0..(nu * (VIT_K as usize)) {
            *px_words.add(i) = u32::from(*(*im).patch.add(i)) << BF16_SHIFT;
        }
        image_rope(im.cast_const(), cs.ptr.cast::<f32>());

        let mut y = resident_alloc(sizes[2]);
        let mut x = resident_alloc(sizes[3]);
        let mut t = resident_alloc(sizes[4]);
        let mut qkv = resident_alloc(sizes[5]);
        let mut hv = resident_alloc(sizes[6]);
        let mut h = resident_alloc(sizes[7]);
        let mut a = resident_alloc(sizes[8]);
        let mut u = resident_alloc(sizes[9]);
        let mut g = resident_alloc(sizes[10]);
        let mut f = resident_alloc(sizes[11]);

        let mut cmd = ops::gpu_begin(gpu);
        vit_linear(
            &raw mut cmd,
            &raw const vit.patch,
            n,
            &raw const px,
            VIT_K as u32,
            &raw const x,
            &raw const vit.patch_b,
        );
        model_commit(&raw mut cmd);

        let blocks = (&raw const vit.b).cast::<VitBlock>();
        for l in 0..VIT_LAYERS {
            let b = blocks.add(l);
            cmd = ops::gpu_begin(gpu);
            vit_norm(
                &raw mut cmd,
                &raw const x,
                &raw const (*b).norm1,
                &raw const y,
                n,
            );
            vit_linear(
                &raw mut cmd,
                &raw const (*b).qkv,
                n,
                &raw const y,
                VIT_DIM,
                &raw const qkv,
                &raw const (*b).b_qkv,
            );
            ops::gpu_select_kernel(&raw mut cmd, K_vit_rope);
            ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const qkv, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const cs, 0);
            ops::gpu_run_kernel(
                &raw mut cmd,
                [VIT_DIM / VIT_TG_THREADS, n, 1],
                [VIT_TG_THREADS, 1, 1],
            );

            ops::gpu_select_kernel(&raw mut cmd, K_vit_heads);
            ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const qkv, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const hv, 0);
            ops::gpu_copy_bytes(
                &raw mut cmd,
                2,
                dims.as_ptr().cast::<c_void>(),
                size_of::<[u32; 2]>(),
            );
            ops::gpu_run_kernel(
                &raw mut cmd,
                [VIT_HEADS_COLS / VIT_TG_THREADS, np, 1],
                [VIT_TG_THREADS, 1, 1],
            );

            ops::gpu_select_kernel(&raw mut cmd, K_vit_attn);
            ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const hv, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const y, 0);
            ops::gpu_copy_bytes(
                &raw mut cmd,
                2,
                dims.as_ptr().cast::<c_void>(),
                size_of::<[u32; 2]>(),
            );
            ops::gpu_run_kernel(
                &raw mut cmd,
                [np / VIT_ATTN_TILE, VIT_HEADS, 1],
                [128, 1, 1],
            );

            vit_linear(
                &raw mut cmd,
                &raw const (*b).o,
                n,
                &raw const y,
                VIT_DIM,
                &raw const t,
                &raw const (*b).b_o,
            );
            vit_add(&raw mut cmd, &raw const x, &raw const t, n);
            vit_norm(
                &raw mut cmd,
                &raw const x,
                &raw const (*b).norm2,
                &raw const y,
                n,
            );
            vit_linear(
                &raw mut cmd,
                &raw const (*b).w1,
                n,
                &raw const y,
                VIT_DIM,
                &raw const h,
                ptr::null(),
            );
            ops::gpu_select_kernel(&raw mut cmd, K_vit_swiglu);
            ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const a, 0);
            ops::gpu_run_kernel(
                &raw mut cmd,
                [VIT_MLP_HIDDEN / VIT_TG_THREADS, n, 1],
                [VIT_TG_THREADS, 1, 1],
            );
            vit_linear(
                &raw mut cmd,
                &raw const (*b).w2,
                n,
                &raw const a,
                VIT_MLP_HIDDEN,
                &raw const t,
                ptr::null(),
            );
            vit_add(&raw mut cmd, &raw const x, &raw const t, n);
            model_commit(&raw mut cmd);
        }

        let gr = [(*im).vh as u32, (*im).vw as u32, (*im).tw as u32];
        cmd = ops::gpu_begin(gpu);
        vit_norm(
            &raw mut cmd,
            &raw const x,
            &raw const vit.norm,
            &raw const y,
            n,
        );
        ops::gpu_select_kernel(&raw mut cmd, K_vit_unfold);
        ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const y, 0);
        ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const u, 0);
        ops::gpu_copy_bytes(
            &raw mut cmd,
            2,
            gr.as_ptr().cast::<c_void>(),
            size_of::<[u32; 3]>(),
        );
        ops::gpu_run_kernel(
            &raw mut cmd,
            [VIT_UNFOLD_DIM / VIT_TG_THREADS, tokens, 1],
            [VIT_TG_THREADS, 1, 1],
        );
        vit_linear(
            &raw mut cmd,
            &raw const vit.a1,
            tokens,
            &raw const u,
            VIT_UNFOLD_DIM,
            &raw const g,
            &raw const vit.a1_b,
        );
        model_commit(&raw mut cmd);
        model_sync();

        ops::threads_apply(
            tu,
            ThreadsPriority::Initiated,
            g.ptr.cast::<c_void>(),
            vit_gelu_row,
        );

        cmd = ops::gpu_begin(gpu);
        vit_linear(
            &raw mut cmd,
            &raw const vit.a2,
            tokens,
            &raw const g,
            DIM as u32,
            &raw const f,
            &raw const vit.a2_b,
        );
        model_commit(&raw mut cmd);
        model_sync();

        let f_words = f.ptr.cast::<u32>();
        for i in 0..(tu * (DIM as usize)) {
            *(*im).rows.add(i) = (*f_words.add(i) >> BF16_SHIFT) as u16;
        }
        let all = [
            &raw mut px,
            &raw mut cs,
            &raw mut x,
            &raw mut y,
            &raw mut t,
            &raw mut qkv,
            &raw mut hv,
            &raw mut h,
            &raw mut a,
            &raw mut u,
            &raw mut g,
            &raw mut f,
        ];
        for buf in all {
            ops::gpu_free(buf);
        }
        memory_pin(weights, 0);
        1
    }
}

/// Registers the borrowed array of `n` prompt images consumed by the active pass's prefill.
///
/// # Safety
/// `im` must remain valid (with `n` readable [`Media`] records) until the prefill completes
/// or a subsequent call clears it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deepseek_set_prefill_images(im: *const Media, n: c_int) {
    // SAFETY: Per-pass globals `imgs` and `nimgs` are swapped across cooperative passes.
    unsafe {
        imgs = im;
        nimgs = n;
    }
}

/// Returns the BF16 embedding row (`DIM` elements) for prompt position `pos` inside an image span.
pub(super) unsafe fn image_row(pos: c_int) -> *const u16 {
    // SAFETY: Caller invokes only on negative-token positions belonging to `imgs[..nimgs]`.
    unsafe {
        let markers = (&raw const image_markers).cast::<Buf>();
        for i in 0..nimgs as usize {
            let im = imgs.add(i);
            let j = pos - (*im).start;
            let n = media_span_length(im);
            if j < 0 || j >= n {
                continue;
            }
            if j == 0 {
                let m0 = markers;
                return (*m0).ptr.add((*m0).off as usize).cast::<u16>();
            }
            if j == n - 1 {
                let m1 = markers.add(1);
                return (*m1).ptr.add((*m1).off as usize).cast::<u16>();
            }
            let stride = (*im).tw + 1;
            let r = (j - 1) / stride;
            let c = (j - 1) % stride;
            if c == (*im).tw {
                let m2 = markers.add(2);
                return (*m2).ptr.add((*m2).off as usize).cast::<u16>();
            }
            if (*im).rows.is_null() {
                die_msg(&format!(
                    "the image at position {} was not encoded",
                    (*im).start
                ));
            }
            return (*im)
                .rows
                .add(((r as usize) * ((*im).tw as usize) + (c as usize)) * (DIM as usize));
        }
        die_msg(&format!(
            "position {pos}: an image's token outside the prompt's images"
        ));
    }
}

/// Measures the minimum per-repetition GPU busy time across three rounds after one warm-up.
unsafe fn timed(reps: c_int, mut body: impl FnMut(*mut GpuCommandBuffer, c_int)) -> f64 {
    // SAFETY: Single engine thread submits and synchronizes GPU timing rounds.
    unsafe {
        let mut best = 1e9f64;
        for round in 0..BENCH_ROUNDS {
            let g = gpu_times(gpu).busy_seconds;
            let mut cmd = ops::gpu_begin(gpu);
            for r in 0..reps {
                body(&raw mut cmd, r);
            }
            model_commit(&raw mut cmd);
            model_sync();
            let dt = gpu_times(gpu).busy_seconds - g;
            if round != 0 && dt < best {
                best = dt;
            }
        }
        best / f64::from(reps)
    }
}

/// Runs the `index_topk` correctness check on 3,000 distinct and tied synthetic scores.
unsafe fn bench_check_index_topk() {
    // SAFETY: `SC`, `SEL`, and `CAND` are sized for `MB` rows after `work_capacity(MB)`.
    unsafe {
        for tied in [false, true] {
            let n = BENCH_TOPK_SCORES;
            let sc = SC.ptr.cast::<f32>();
            for i in 0..n {
                let iu = i as u32;
                *sc.add(i) = if tied {
                    ((iu.wrapping_mul(7919)) % 13) as f32
                } else {
                    ((iu.wrapping_mul(BENCH_HASH_MULT)) % 100_003) as f32 - 50_000.0
                };
            }
            let ix = IndexParams {
                pos: (n - 1) as u32,
                ratio: 1,
                stride: opt.ctx as u32,
                cand: 0,
                packed: 0,
                page_shift: 0,
                slice_off: 0,
            };
            let mut cmd = ops::gpu_begin(gpu);
            ops::gpu_select_kernel(&raw mut cmd, K_index_topk);
            ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const SC, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const SEL, 0);
            ops::gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const ix).cast::<c_void>(),
                size_of::<IndexParams>(),
            );
            ops::gpu_bind_buffer(&raw mut cmd, 3, &raw const CAND, 0);
            ops::gpu_run_kernel(&raw mut cmd, [1, 1, 1], [1024, 1, 1]);
            model_commit(&raw mut cmd);
            model_sync();

            let sel = SEL.ptr.cast::<c_int>();
            let mut sorted = vec![0.0f32; n];
            ptr::copy_nonoverlapping(sc, sorted.as_mut_ptr(), n);
            for i in 0..BENCH_TOPK_KEEP {
                for j in (i + 1)..n {
                    if sorted[j] > sorted[i] {
                        sorted.swap(i, j);
                    }
                }
            }
            let kth = sorted[BENCH_TOPK_KEEP - 1];
            let mut above = 0usize;
            for i in 0..n {
                if *sc.add(i) > kth {
                    above += 1;
                }
            }
            let mut ok = *sel == BENCH_TOPK_KEEP as c_int;
            let mut at_kth = 0usize;
            for k in 0..BENCH_TOPK_KEEP {
                if !ok {
                    break;
                }
                let p = *sel.add(1 + k);
                ok = p >= 0
                    && (p as usize) < n
                    && (k == 0 || p > *sel.add(k))
                    && *sc.add(p as usize) >= kth;
                if ok && *sc.add(p as usize) == kth {
                    at_kth += 1;
                }
                if k == BENCH_TOPK_KEEP - 1 {
                    ok = ok && at_kth == BENCH_TOPK_KEEP - above;
                }
            }
            eprintln!(
                "index_topk of 3000 {} scores: {}",
                if tied { "tied" } else { "distinct" },
                if ok { "matches" } else { "MISMATCH" }
            );
        }
    }
}

/// Runs the layer-20 `cand_topk` + masked `index_topk` correctness check on 40,000 scores.
unsafe fn bench_check_cand_topk() {
    // SAFETY: `SC`, `SEL`, and `CAND` are allocated by `work_capacity(MB)`.
    unsafe {
        let n = BENCH_CAND_SCORES;
        let nb = n.div_ceil(8);
        let sc = SC.ptr.cast::<f32>();
        let mut best = vec![0.0f32; nb];
        let mut sorted = vec![0.0f32; n];
        for i in 0..n {
            *sc.add(i) = (((i as u32).wrapping_mul(BENCH_HASH_MULT)) % 100_003) as f32 - 50_000.0;
        }
        let ix = IndexParams {
            pos: (n - 1) as u32,
            ratio: 1,
            stride: n as u32,
            cand: (nb.div_ceil(32)) as u32,
            packed: 0,
            page_shift: 0,
            slice_off: 0,
        };
        let mut cmd = ops::gpu_begin(gpu);
        ops::gpu_select_kernel(&raw mut cmd, K_cand_topk);
        ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const SC, 0);
        ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const CAND, 0);
        ops::gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const ix).cast::<c_void>(),
            size_of::<IndexParams>(),
        );
        ops::gpu_run_kernel(&raw mut cmd, [1, 1, 1], [1024, 1, 1]);

        ops::gpu_select_kernel(&raw mut cmd, K_index_topk);
        ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const SC, 0);
        ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const SEL, 0);
        ops::gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const ix).cast::<c_void>(),
            size_of::<IndexParams>(),
        );
        ops::gpu_bind_buffer(&raw mut cmd, 3, &raw const CAND, 0);
        ops::gpu_run_kernel(&raw mut cmd, [1, 1, 1], [1024, 1, 1]);
        model_commit(&raw mut cmd);
        model_sync();

        for (b, slot) in best.iter_mut().enumerate() {
            if b == nb - 1 {
                *slot = f32::INFINITY;
            } else {
                let mut mx = *sc.add(b * 8);
                for i in (b * 8 + 1)..(b * 8 + 8) {
                    mx = mx.max(*sc.add(i));
                }
                *slot = mx;
            }
        }
        sorted[..nb].copy_from_slice(&best);
        sorted[..nb].sort_by(|a, b| b.total_cmp(a));
        let bits = CAND.ptr.cast::<u32>();
        let kth = sorted[(CAND_TOP - 1) as usize];
        let mut kept = 0 as c_int;
        let mut ok = true;
        let mut m = 0usize;
        for (b, &bv) in best.iter().enumerate() {
            let inside = ((*bits.add(b / 32) >> (b % 32)) & 1) != 0;
            ok &= inside == (bv >= kth);
            if inside {
                kept += 1;
                let end = (b * 8 + 8).min(n);
                for i in (b * 8)..end {
                    sorted[m] = *sc.add(i);
                    m += 1;
                }
            }
        }
        sorted[..m].sort_by(|a, b| b.total_cmp(a));
        let sel = SEL.ptr.cast::<c_int>();
        let mut good = *sel == BENCH_TOPK_KEEP as c_int;
        let mut above = 0usize;
        let cand_kth = sorted[BENCH_TOPK_KEEP - 1];
        for b in 0..nb {
            if ((*bits.add(b / 32) >> (b % 32)) & 1) != 0 {
                let end = (b * 8 + 8).min(n);
                for i in (b * 8)..end {
                    if *sc.add(i) > cand_kth {
                        above += 1;
                    }
                }
            }
        }
        let mut at = 0usize;
        for k in 0..BENCH_TOPK_KEEP {
            if !good {
                break;
            }
            let p = *sel.add(1 + k);
            let pu = p as usize;
            good = p >= 0
                && pu < n
                && (k == 0 || p > *sel.add(k))
                && ((*bits.add(pu / 256) >> ((pu / 8) % 32)) & 1) != 0
                && *sc.add(pu) >= cand_kth;
            if good && *sc.add(pu) == cand_kth {
                at += 1;
            }
            if k == BENCH_TOPK_KEEP - 1 {
                good = good && at == BENCH_TOPK_KEEP - above;
            }
        }
        eprintln!(
            "cand_topk of {nb} blocks: {kept} kept, {}; index_topk within them: {}",
            if ok && kept == CAND_TOP {
                "matches"
            } else {
                "MISMATCH"
            },
            if good { "matches" } else { "MISMATCH" }
        );
    }
}

/// Runs kernel bandwidth, multi-row equivalence, top-k, signal latency, and clock-keeper checks.
///
/// # Safety
/// `deepseek_load` must have succeeded before calling this function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deepseek_run_bench() {
    // SAFETY: Single engine thread runs standalone GPU timing passes on the loaded model.
    unsafe {
        work_capacity(MB);
        let mats: [(&str, LayerMat, *const Buf); 8] = [
            ("wq_a  1280x5120 fp8", sel_wq_a, &raw const XQ),
            ("wq_b  32768x1280 fp8", sel_wq_b, &raw const QRQ),
            ("wkv   512x5120 fp8", sel_wkv, &raw const XQ),
            ("wo_a  8192x4096 fp8", sel_wo_a, &raw const O),
            ("wo_b  5120x8192 fp8", sel_wo_b, &raw const OA),
            ("sh1   2304x5120 fp8", sel_sh1, &raw const XQ),
            ("sh2   5120x2304 fp8", sel_sh2, &raw const SHH),
            ("gate  384x5120 bf16", sel_gate, &raw const X),
        ];
        for (name, pick, input) in mats {
            let w0 = pick(layer_ptr(0));
            let tm = timed(LAYERS, |c, r| {
                let w = pick(layer_ptr(r % LAYERS));
                linear(
                    c,
                    LinearArgs {
                        w,
                        m: BENCH_MM_ROWS,
                        input,
                        in_off: 0,
                        lda: (*w).k as u32,
                        out: &raw const Q,
                        out_off: 0,
                        ldy: (*w).n as u32,
                        round: 1,
                    },
                );
            });
            let t = timed(LAYERS, |c, r| {
                let w = pick(layer_ptr(r % LAYERS));
                linear(
                    c,
                    LinearArgs {
                        w,
                        m: 1,
                        input,
                        in_off: 0,
                        lda: (*w).k as u32,
                        out: &raw const AO,
                        out_off: 0,
                        ldy: (*w).n as u32,
                        round: 1,
                    },
                );
            });
            let bytes = f64::from((*w0).n)
                * f64::from((*w0).k)
                * if (*w0).s.obj.is_null() { 2.0 } else { 1.0 };
            let tflops = 2.0 * f64::from(BENCH_MM_ROWS) * f64::from((*w0).n) * f64::from((*w0).k)
                / tm
                / 1e12;
            eprintln!(
                "{name:<24} {:8.1} us {:7.1} GB/s | 1024 rows {:8.1} us {:6.1} TFLOPS",
                t * 1e6,
                bytes / t / 1e9,
                tm * 1e6,
                tflops
            );
        }

        let verify_cases: [(&str, LayerMat); 3] = [
            ("wo_a (grouped fp8)", sel_wo_a),
            ("wq_b (fp8)", sel_wq_b),
            ("gate (bf16)", sel_gate),
        ];
        for (name, pick) in verify_cases {
            let w = pick(layer_ptr(BENCH_VERIFY_LAYER));
            let wk = (*w).k as usize;
            let wn = (*w).n as usize;
            let input = SC.ptr.cast::<f32>();
            for j in 0..((BENCH_VERIFY_ROWS as usize) * wk) {
                *input.add(j) =
                    (((j as u32).wrapping_mul(BENCH_HASH_MULT)) % 2001) as f32 / 1000.0 - 1.0;
            }
            let mut cmd = ops::gpu_begin(gpu);
            for r in 0..BENCH_VERIFY_ROWS as usize {
                linear(
                    &raw mut cmd,
                    LinearArgs {
                        w,
                        m: 1,
                        input: &raw const SC,
                        in_off: r * wk * F32_BYTES,
                        lda: wk as u32,
                        out: &raw const O,
                        out_off: r * wn * F32_BYTES,
                        ldy: wn as u32,
                        round: 1,
                    },
                );
            }
            linear(
                &raw mut cmd,
                LinearArgs {
                    w,
                    m: BENCH_VERIFY_ROWS,
                    input: &raw const SC,
                    in_off: 0,
                    lda: wk as u32,
                    out: &raw const Q,
                    out_off: 0,
                    ldy: wn as u32,
                    round: 1,
                },
            );
            model_commit(&raw mut cmd);
            model_sync();
            let diff = libc::memcmp(
                O.ptr.cast::<c_void>(),
                Q.ptr.cast::<c_void>(),
                (BENCH_VERIFY_ROWS as usize) * wn * F32_BYTES,
            ) != 0;
            let t1 = timed(LAYERS, |c, r| {
                let lw = pick(layer_ptr(r % LAYERS));
                linear(
                    c,
                    LinearArgs {
                        w: lw,
                        m: 1,
                        input: &raw const SC,
                        in_off: 0,
                        lda: (*lw).k as u32,
                        out: &raw const AO,
                        out_off: 0,
                        ldy: (*lw).n as u32,
                        round: 1,
                    },
                );
            });
            let mut ratios = [0.0f64; 3];
            for (j, slot) in ratios.iter_mut().enumerate() {
                let bm = 2 << j;
                *slot = timed(LAYERS, |c, r| {
                    let lw = pick(layer_ptr(r % LAYERS));
                    linear(
                        c,
                        LinearArgs {
                            w: lw,
                            m: bm,
                            input: &raw const SC,
                            in_off: 0,
                            lda: (*lw).k as u32,
                            out: &raw const Q,
                            out_off: 0,
                            ldy: (*lw).n as u32,
                            round: 1,
                        },
                    );
                }) / t1;
            }
            eprintln!(
                "{name:<24} 4 rows at once {} each row alone; 2, 4, 8 rows take {:.2}, {:.2}, {:.2} x one row's time",
                if diff { "DIFFER from" } else { "equal" },
                ratios[0],
                ratios[1],
                ratios[2]
            );
        }

        let head_t = timed(BENCH_VERIFY_ROWS, |c, _r| head_out(c, 1, &raw const logits));
        let q6 = !head_q6.obj.is_null();
        let head_name = if q6 {
            "head  129280x5120 q6_k"
        } else {
            "head  129280x5120 bf16"
        };
        let head_bpe = if q6 { Q6_K_BYTES_PER_ELEM } else { 2.0 };
        eprintln!(
            "{head_name:<24} {:8.1} us {:7.1} GB/s",
            head_t * 1e6,
            f64::from(VOCAB) * f64::from(DIM) * head_bpe / head_t / 1e9
        );

        let idx: [c_int; TOPK as usize] = [0, 1, 2, 3, 4, 5];
        let wts: [f32; TOPK as usize] = [0.1; TOPK as usize];
        for l in 0..BENCH_EXPERT_LAYERS {
            expert_store_read_and_wait(experts_store, l, idx.as_ptr(), TOPK);
        }
        let exp_t = timed(BENCH_SMALL_REPS, |c, r| {
            ptr::copy_nonoverlapping(idx.as_ptr(), RT.ptr.cast::<c_int>(), TOPK as usize);
            ptr::copy_nonoverlapping(
                wts.as_ptr(),
                RT.ptr.add(RT_WEIGHT_BYTE_OFF).cast::<f32>(),
                TOPK as usize,
            );
            model_commit(c);
            held_release();
            let b = Batch {
                m: 1,
                pos: 0,
                row: 0,
            };
            routed_rows(
                c,
                &b,
                r % BENCH_EXPERT_LAYERS,
                RoutedRowsArgs {
                    ahead: AHEAD,
                    inflight: INFLIGHT,
                    approx: false,
                    may_split: false,
                },
            );
        });
        let mut ebytes = 0.0f64;
        let spans_ptr = (&raw const expert_span).cast::<[[FileSpan; 3]; EXPERTS as usize]>();
        let counts_ptr = (&raw const expert_spans).cast::<c_int>();
        for l in 0..BENCH_EXPERT_LAYERS as usize {
            let count = *counts_ptr.add(l) as usize;
            let row0 = (*spans_ptr.add(l)).as_ptr().cast::<FileSpan>();
            for k in 0..count {
                ebytes += ((*row0.add(k)).len as f64) / f64::from(BENCH_EXPERT_LAYERS);
            }
        }
        eprintln!(
            "{:<24} {:8.1} us {:7.1} GB/s",
            "6 routed experts",
            exp_t * 1e6,
            f64::from(TOPK) * ebytes / exp_t / 1e9
        );

        let t0 = monotonic_seconds();
        for _ in 0..BENCH_SIGNAL_REPS {
            let mut cmd = ops::gpu_begin(gpu);
            quant(&raw mut cmd, &raw const X, &raw const XQ, DIM as usize);
            let v = ops::gpu_signal(&raw mut cmd, event);
            model_commit(&raw mut cmd);
            model_wait_signal(v);
        }
        model_sync();
        eprintln!(
            "{:<24} {:8.1} us",
            "signal round trip",
            (monotonic_seconds() - t0) / (BENCH_SIGNAL_REPS as f64) * 1e6
        );

        bench_check_index_topk();
        bench_check_cand_topk();

        for mode in 0..3 {
            let gap = if mode != 0 { BENCH_IDLE_GAP_MS } else { 0 };
            let mut busy = 0.0f64;
            for r in 0..BENCH_SMALL_REPS {
                if mode == 2 {
                    keep_clock(BENCH_KEEP_CLOCK_S);
                }
                let a = monotonic_seconds();
                while monotonic_seconds() - a < f64::from(gap) * 1e-3 {}
                let g = gpu_times(gpu).busy_seconds;
                let mut cmd = ops::gpu_begin(gpu);
                for k in 0..BENCH_IDLE_MATS {
                    let w = sel_wq_a(layer_ptr((r * BENCH_IDLE_MATS + k) % LAYERS));
                    linear(
                        &raw mut cmd,
                        LinearArgs {
                            w,
                            m: 1,
                            input: &raw const XQ,
                            in_off: 0,
                            lda: (*w).k as u32,
                            out: &raw const AO,
                            out_off: 0,
                            ldy: (*w).n as u32,
                            round: 1,
                        },
                    );
                }
                model_commit(&raw mut cmd);
                model_sync();
                busy += gpu_times(gpu).busy_seconds - g;
            }
            eprintln!(
                "6 x wq_a after {gap} ms {} {:8.1} us",
                if mode == 2 { "kept busy" } else { "idle     " },
                busy / f64::from(BENCH_SMALL_REPS) * 1e6
            );
        }

        state_prepare_write(active, 0, BENCH_ATTEND_PREPARE);
        let sel = SEL.ptr.cast::<c_int>();
        *sel = BENCH_TOPK_KEEP as c_int;
        for i in 0..BENCH_TOPK_KEEP {
            *sel.add(1 + i) = i as c_int;
        }
        let hc_t = timed(BENCH_SMALL_REPS, |c, _r| {
            hc_mix(
                c,
                HcMixArgs {
                    m: 1,
                    h: &raw const HS,
                    h_off: 0,
                    y: layer_ptr(BENCH_LAYER_IDX),
                    ffn: false,
                    mix: &raw const MA,
                    mix_off: 0,
                    pre: &raw const MF,
                    pre_off: 0,
                    xp: ptr::null(),
                },
            );
        });
        eprintln!("{:<24} {:8.1} us", "hc mix, split, pre-norm", hc_t * 1e6);

        let att_t = timed(BENCH_SMALL_REPS, |c, _r| {
            let l2 = layer_ptr(BENCH_KV_SRC_LAYER);
            let l5 = layer_ptr(BENCH_LAYER_IDX);
            let at = Att {
                win: Win {
                    pos: BENCH_ATTEND_POS,
                    base: 0,
                    modulus: ring_rows() as u32,
                },
                first: 0,
                comp_rows: 1,
                packed: u32::from(ds_opt().packed_state_rows != 0),
                slice_off: (*l2).comp_off as u64,
                page_shift: (*l2).kv_page_shift,
                pad: 0,
            };
            attend_one(
                c,
                AttendOneArgs {
                    q: &raw const Q,
                    q_off: 0,
                    ring: &raw const (*l5).ring,
                    comp: &raw const (*active).kv.gpu_addrs,
                    sel: &raw const SEL,
                    sel_off: 0,
                    sink: &raw const (*l5).sink,
                    cs: &raw const cs_comp,
                    cs_off: 0,
                    o: &raw const O,
                    o_off: 0,
                    at: &raw const at,
                },
            );
        });
        eprintln!(
            "{:<24} {:8.1} us",
            "attention (&cmd, 640 rows)",
            att_t * 1e6
        );
    }
}
