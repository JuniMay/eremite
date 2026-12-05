//! Kernel and end-to-end microbenchmarks (`--bench`) for Inkling-2-Mini.

use core::ffi::c_int;
use core::ptr;

use crate::base::{die_msg, monotonic_seconds};
use crate::engine::expert_store::expert_store_layer_is_reachable;
use crate::gpu::{
    Buf, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_run_kernel, gpu_select_kernel, gpu_times,
};
use crate::model::abi::ModelState;

use super::dispatch::{
    AttendDecodeParam, AttendPrefillParam, AttendSlabParam, AttnResArgs, Bf16Linear2Args,
    Fp8DequantParam, LinShape, MoeExpertArgs, MoeGroupIndParam, MsgGateArgs, QkvrParam, RouteParam,
    SconvRingRef, SoftcapParam, copy_param, encode_moe_experts, encode_moe_m1_fused, run_attn_res,
    run_bf16_linear, run_bf16_linear2, run_msg_gate, run_qgrs, run_rmsnorm, run_sconv_static,
    run_unembed_softcap,
};
use super::mtp::{INK2_MTP_MAX_DRAFTS, inkling2_mtp_active_drafts, inkling2_mtp_propose};
use super::{
    ATTEND_MULTI_ROWS, Bf16Lin, COMBINE_THREADS, CONV_K_OFF, CONV_MLP_OFF, CONV_V_OFF,
    DECODE_PART_TARGET, DECODE_SLIDE_PART_TARGET, DECODE_THREADS, ELEM_THREADS,
    FP8_PREFILL_SLAB_ROWS, ForwardArgs, INK2_CORE_LAYERS, INK2_CORE_START, INK2_DIM, INK2_EXPERTS,
    INK2_GLOBAL_COUNT, INK2_HEADS, INK2_INTER, INK2_KV_DIM, INK2_KV_HEADS, INK2_MXFP8_BLOCK,
    INK2_NVFP4_BLOCK, INK2_PHYS_LAYERS, INK2_SLIDE_COUNT, INK2_SLIDE_RING, INK2_TOPK,
    INK2_TOTAL_LAYERS, INK2_VOCAB, INK2_W13_ROWS, Ink2MoeTile, Ink2State, LOGIT_SOFTCAP,
    LOGITS_STRIDE, MAX_DECODE_PARTS, MOE_MM_GROUP_MAX, MOE_MM_TILE, MOE_MV_ROWS_PER_TG,
    PREFILL_CHUNK, PREFILL_Q_GROUP, PREFILL_THREADS, PhysLayer, QGRS_ROWS, QKVR_HEADS,
    QKVR_THREADS, ROUTE_SCALE, ROUTE_THREADS, ROW_THREADS, VEC4_WIDTH, conv_ring_off, ensure_work,
    global, held_release_all, hold_layer_if_needed, ink2_state_free, ink2_state_new,
    inkling2_group_expert_tiles, model_commit, model_sync, pass_local, refresh_layer_table,
    run_forward, slide_ring_off, state_prepare_write,
};

/// Total timing rounds (`1` warm-up plus `3` measured rounds).
const BENCH_ROUNDS: c_int = 4;

/// Batch size for verify-mode kernel benchmarks.
const BENCH_VERIFY_ROWS: c_int = 8;

/// Batch size for prefill-mode kernel benchmarks.
const BENCH_PREFILL_ROWS: c_int = 512;

/// Simulated KV sequence position for attention and short-convolution benchmarks.
const BENCH_KV_POS: c_int = 1536;

/// Repetitions for MXFP8 routed MoE timing batches.
const BENCH_EXPERT_REPS: c_int = 16;

/// Repetitions for unembedding and logit-softcap timing batches.
const BENCH_HEAD_REPS: c_int = 4;

/// Repetitions for lightweight per-visit kernel benchmarks.
const BENCH_SMALL_REPS: c_int = 48;

/// Number of physical NVFP4 expert layers.
const BENCH_NVFP4_LAYERS: c_int = 20;

/// Number of physical MXFP8 expert layers.
const BENCH_MXFP8_LAYERS: c_int = 4;

/// Number of logical visits that run loop message gating.
const BENCH_MSG_VISITS: c_int = 24;

/// Number of logical sliding-window attention visits.
const BENCH_SLIDE_VISITS: c_int = 40;

/// Number of logical global attention visits.
const BENCH_GLOBAL_VISITS: c_int = 8;

/// Synthetic unique routed experts activated in `m = 8` verify benchmarks.
const BENCH_VERIFY_EXPERTS: c_int = 36;

/// Completed AttnRes blocks benchmarked in `bench_attn_res`.
const BENCH_ATTN_RES_BLOCKS: c_int = 3;

/// Sub-ring kind index for the post-MLP short-convolution ring.
const SCONV_KIND_MLP: c_int = 3;

/// Base synthetic token ID used for end-to-end forward benchmarks.
const BENCH_TOK_BASE: c_int = 100;

/// Modulus for synthetic token IDs used in end-to-end forward benchmarks.
const BENCH_TOK_MOD: c_int = 1000;

/// Single-token decode iterations timed in the end-to-end benchmark.
const BENCH_DECODE_STEPS: c_int = 8;

/// Multi-row verify iterations timed in the end-to-end benchmark.
const BENCH_VERIFY_STEPS: c_int = 4;

/// MTP proposal iterations timed in the end-to-end benchmark.
const BENCH_MTP_STEPS: c_int = 4;

/// Forward logits mode selecting last-row logits only.
const LOGITS_MODE_LAST: c_int = 1;

/// Forward logits mode selecting logits for every input row.
const LOGITS_MODE_ALL: c_int = 2;

/// Initial sentinel elapsed time in seconds for minimum-time tracking.
const INIT_BEST_SECONDS: f64 = 1e9;

/// Microseconds per second for table display.
const US_PER_SEC: f64 = 1e6;

/// Milliseconds per second for table display.
const MS_PER_SEC: f64 = 1e3;

/// Bytes per decimal gigabyte for bandwidth display.
const BYTES_PER_GB: f64 = 1e9;

/// Floating-point operations per decimal teraflop for throughput display.
const FLOPS_PER_TFLOP: f64 = 1e12;

/// Bytes per BF16 weight element.
const BF16_BYTES: f64 = 2.0;

/// Floating-point operations per multiply-accumulate.
const FMA_FLOPS: f64 = 2.0;

/// Packed NVFP4 values stored in one byte.
const NVFP4_PACK_DIV: f64 = 2.0;

/// Identifies which dense `Bf16Lin` matrix inside [`PhysLayer`] to benchmark.
#[derive(Clone, Copy)]
enum BenchLinField {
    /// Attention query projection `wq`.
    Wq,
    /// Attention key projection `wk`.
    Wk,
    /// Attention output projection `wo`.
    Wo,
    /// MoE router projection `router_w`.
    Router,
    /// Loop query message controller down projection `ctrl_q.down`.
    CtrlQDown,
}

impl BenchLinField {
    /// Returns a raw pointer to the selected projection inside `pl`.
    const fn select(self, pl: *const PhysLayer) -> *const Bf16Lin {
        // SAFETY: Only computes field pointer offsets inside `pl`.
        unsafe {
            match self {
                Self::Wq => &raw const (*pl).wq,
                Self::Wk => &raw const (*pl).wk,
                Self::Wo => &raw const (*pl).wo,
                Self::Router => &raw const (*pl).router_w,
                Self::CtrlQDown => &raw const (*pl).ctrl_q.down,
            }
        }
    }
}

/// Metadata row describing one dense BF16 linear microbenchmark.
struct LinBenchSpec {
    /// Fixed-width display label.
    name: &'static str,
    /// Field selector inside [`PhysLayer`].
    field: BenchLinField,
    /// Input GPU scratch buffer.
    input: *const Buf,
    /// Output GPU scratch buffer.
    output: *const Buf,
    /// First physical layer cycled across repetitions.
    layer_base: c_int,
    /// Number of physical layers cycled across repetitions.
    layer_count: c_int,
}

/// Parameters shared by routed MoE benchmark runs.
#[derive(Clone, Copy)]
struct MoeBenchCfg {
    /// Active row count.
    rows: c_int,
    /// Number of tile descriptors in `work.tiles`.
    ntiles: c_int,
    /// Nonzero to dispatch matrix-vector kernels.
    run_mv: c_int,
    /// Nonzero to dispatch matrix-matrix kernels.
    run_mm: c_int,
    /// First physical layer cycled across repetitions.
    layer_base: c_int,
    /// Number of physical layers cycled across repetitions.
    layer_count: c_int,
    /// Temporary state holding short-convolution rings for fused `m = 1`.
    state: *const Ink2State,
}

/// Times `reps` calls to `encode` inside one command buffer, returning the best
/// GPU seconds per call across `BENCH_ROUNDS - 1` measured rounds after one warm-up.
unsafe fn bench_timed(reps: c_int, mut encode: impl FnMut(*mut GpuCommandBuffer, c_int)) -> f64 {
    let mut best = INIT_BEST_SECONDS;
    // SAFETY: Submits synchronized single-pass command buffers on the global GPU.
    unsafe {
        let gpu = (*global()).gpu;
        for round in 0..BENCH_ROUNDS {
            let g0 = gpu_times(gpu).busy_seconds;
            let mut cmd = gpu_begin(gpu);
            for r in 0..reps {
                encode(&raw mut cmd, r);
            }
            model_commit(&raw mut cmd);
            model_sync();
            let dt = gpu_times(gpu).busy_seconds - g0;
            if round > 0 && dt < best {
                best = dt;
            }
        }
    }
    best / f64::from(reps)
}

/// Dispatches routed MoE experts across cycling layers described by `cfg`.
unsafe fn bench_encode_moe(c: *mut GpuCommandBuffer, r: c_int, cfg: MoeBenchCfg) {
    // SAFETY: Caller verified all layers are resident and `work.tiles` is populated.
    unsafe {
        let g = global();
        let l = (cfg.layer_base + (r % cfg.layer_count)) as usize;
        let pl = &raw const (*g).layers[l];
        let tbl = &raw const (*g).layer_table[l];
        if cfg.rows == 1 && cfg.run_mm == 0 {
            encode_moe_m1_fused(
                c,
                pl,
                tbl,
                cfg.state,
                r % INK2_TOTAL_LAYERS,
                BENCH_KV_POS,
                0,
            );
            return;
        }
        encode_moe_experts(
            c,
            &MoeExpertArgs {
                pl,
                expert_table: tbl,
                rows: cfg.rows,
                ntiles: cfg.ntiles,
                run_mv: cfg.run_mv,
                run_mm: cfg.run_mm,
                run_combine: 1,
            },
        );
    }
}

/// Dispatches `qkvr_prep` (fused with K/V short convolution on `m = 1`).
unsafe fn bench_encode_qkvr_rel(
    c: *mut GpuCommandBuffer,
    r: c_int,
    rows: c_int,
    s: *const Ink2State,
) {
    // SAFETY: Caller provides a valid active command buffer and initialized state.
    unsafe {
        let g = global();
        let w = &raw const (*pass_local()).work;
        let k_tbl = &raw const (*g).kernels;
        let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
        let fp8 = (*g).opt.family.inkling2.fp8_kv != 0;
        let qp = QkvrParam {
            rows: rows as u32,
            q_stride: (*w).q_stride as u32,
            pos0: BENCH_KV_POS as u32,
            ring_rows: INK2_SLIDE_RING as u32,
            is_global: 0,
            batched: 0,
            page_shift: 0,
            k_slice_off: 0,
            v_slice_off: 0,
            skip_kv: 0,
        };
        if rows == 1 {
            gpu_select_kernel(
                c,
                if fp8 {
                    (*k_tbl).sconv_qkvr_fp8_m1
                } else {
                    (*k_tbl).sconv_qkvr_m1
                },
            );
            gpu_bind_buffer(c, 0, &raw const (*w).q_raw, 0);
            gpu_bind_buffer(c, 1, &raw const (*w).k_raw, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).v_raw, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).r_raw, 0);
            gpu_bind_buffer(
                c,
                4,
                &raw const (*s).conv_ring,
                conv_ring_off(0, CONV_K_OFF),
            );
            gpu_bind_buffer(c, 5, &raw const (*pl).k_sconv_w, 0);
            gpu_bind_buffer(
                c,
                6,
                &raw const (*s).conv_ring,
                conv_ring_off(0, CONV_V_OFF),
            );
            gpu_bind_buffer(c, 7, &raw const (*pl).v_sconv_w, 0);
            gpu_bind_buffer(c, 8, &raw const (*pl).q_clip_scale, 0);
            gpu_bind_buffer(c, 9, &raw const (*pl).rel_clip_scale, 0);
            gpu_bind_buffer(c, 10, &raw const (*w).q_hm, 0);
            gpu_bind_buffer(c, 11, &raw const (*s).slide_kv, 0);
            gpu_bind_buffer(c, 12, &raw const (*s).slide_kv, slide_ring_off(0, 1));
            gpu_bind_buffer(c, 13, &raw const (*w).r_out, 0);
            copy_param(c, 14, &qp);
            gpu_run_kernel(c, QKVR_HEADS, 1, 1, QKVR_THREADS, 1, 1);
            return;
        }
        gpu_select_kernel(
            c,
            if fp8 {
                (*k_tbl).qkvr_prep_fp8
            } else {
                (*k_tbl).qkvr_prep
            },
        );
        gpu_bind_buffer(c, 0, &raw const (*w).q_raw, 0);
        gpu_bind_buffer(c, 1, &raw const (*w).k_conv, 0);
        gpu_bind_buffer(c, 2, &raw const (*w).v_conv, 0);
        gpu_bind_buffer(c, 3, &raw const (*w).r_raw, 0);
        gpu_bind_buffer(c, 4, &raw const (*pl).q_clip_scale, 0);
        gpu_bind_buffer(c, 5, &raw const (*pl).rel_clip_scale, 0);
        gpu_bind_buffer(c, 6, &raw const (*w).q_hm, 0);
        gpu_bind_buffer(c, 7, &raw const (*s).slide_kv, 0);
        gpu_bind_buffer(c, 8, &raw const (*s).slide_kv, slide_ring_off(0, 1));
        gpu_bind_buffer(c, 9, &raw const (*w).r_out, 0);
        gpu_bind_buffer(c, 10, &raw const (*w).kv_tgt, 0);
        copy_param(c, 11, &qp);
        gpu_run_kernel(c, QKVR_HEADS, rows as u32, 1, QKVR_THREADS, 1, 1);
    }
}

/// Dispatches decode or prefill attention on global (`pos = BENCH_KV_POS`) or
/// sliding KV with on-the-fly relative position bias.
unsafe fn bench_encode_attend(
    c: *mut GpuCommandBuffer,
    r: c_int,
    rows: c_int,
    is_prefill: bool,
    is_global: bool,
    s: *const Ink2State,
) {
    // SAFETY: Caller prepared `s` covering `BENCH_KV_POS + rows` positions.
    unsafe {
        let g = global();
        let w = &raw const (*pass_local()).work;
        let k_tbl = &raw const (*g).kernels;
        let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
        let fp8 = (*g).opt.family.inkling2.fp8_kv != 0;
        let slot = if is_global {
            r % INK2_GLOBAL_COUNT
        } else {
            r % INK2_SLIDE_COUNT
        };
        let kv_buf = if is_global {
            &raw const (*s).global_kv.gpu_addrs
        } else {
            &raw const (*s).slide_kv
        };
        let k_off = if is_global {
            0
        } else {
            slide_ring_off(slot, 0)
        };
        let v_off = if is_global {
            0
        } else {
            slide_ring_off(slot, 1)
        };
        let ring_rows = if is_global { 0 } else { INK2_SLIDE_RING as u32 };
        let window = if is_global {
            0
        } else {
            super::INK2_WINDOW as u32
        };
        let page_shift = if is_global {
            (*s).global_kv.layout.page_shift
        } else {
            0
        };
        let slice_bytes = (*s).global_kv.layout.slice_bytes;
        let k_slice_off = if is_global {
            ((2 * slot) as usize * slice_bytes) as u32
        } else {
            0
        };
        let v_slice_off = if is_global {
            ((2 * slot + 1) as usize * slice_bytes) as u32
        } else {
            0
        };

        if is_prefill {
            let q_tiles = (rows as u32).div_ceil(PREFILL_Q_GROUP as u32);
            if !fp8 {
                let app = AttendPrefillParam {
                    rows: rows as u32,
                    q_stride: (*w).q_stride as u32,
                    pos0: BENCH_KV_POS as u32,
                    ring_rows,
                    window,
                    page_shift,
                    k_slice_off,
                    v_slice_off,
                };
                gpu_select_kernel(c, (*k_tbl).attend_prefill_rel);
                gpu_bind_buffer(c, 0, &raw const (*w).q_hm, 0);
                gpu_bind_buffer(c, 1, kv_buf, k_off);
                gpu_bind_buffer(c, 2, kv_buf, v_off);
                gpu_bind_buffer(c, 3, &raw const (*w).r_out, 0);
                gpu_bind_buffer(c, 4, &raw const (*pl).rel_proj_t, 0);
                gpu_bind_buffer(c, 5, &raw const (*w).sink, 0);
                gpu_bind_buffer(c, 6, &raw const (*w).gate, 0);
                gpu_bind_buffer(c, 7, &raw const (*w).attn_out, 0);
                copy_param(c, 8, &app);
                gpu_run_kernel(
                    c,
                    q_tiles * (INK2_HEADS as u32),
                    1,
                    1,
                    PREFILL_THREADS,
                    1,
                    1,
                );
            } else if !is_global {
                let dp = Fp8DequantParam {
                    start_row: 0,
                    n_rows: INK2_SLIDE_RING as u32,
                    page_shift: 0,
                    k_slice_off: 0,
                    v_slice_off: 0,
                };
                gpu_select_kernel(c, (*k_tbl).fp8_dequant_kv);
                gpu_bind_buffer(c, 0, kv_buf, k_off);
                gpu_bind_buffer(c, 1, kv_buf, v_off);
                gpu_bind_buffer(c, 2, &raw const (*w).deq_k, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).deq_v, 0);
                copy_param(c, 4, &dp);
                gpu_run_kernel(c, INK2_SLIDE_RING as u32, 1, 1, ROW_THREADS, 1, 1);

                let app = AttendPrefillParam {
                    rows: rows as u32,
                    q_stride: (*w).q_stride as u32,
                    pos0: BENCH_KV_POS as u32,
                    ring_rows,
                    window,
                    page_shift: 0,
                    k_slice_off: 0,
                    v_slice_off: 0,
                };
                gpu_select_kernel(c, (*k_tbl).attend_prefill_rel);
                gpu_bind_buffer(c, 0, &raw const (*w).q_hm, 0);
                gpu_bind_buffer(c, 1, &raw const (*w).deq_k, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).deq_v, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).r_out, 0);
                gpu_bind_buffer(c, 4, &raw const (*pl).rel_proj_t, 0);
                gpu_bind_buffer(c, 5, &raw const (*w).sink, 0);
                gpu_bind_buffer(c, 6, &raw const (*w).gate, 0);
                gpu_bind_buffer(c, 7, &raw const (*w).attn_out, 0);
                copy_param(c, 8, &app);
                gpu_run_kernel(
                    c,
                    q_tiles * (INK2_HEADS as u32),
                    1,
                    1,
                    PREFILL_THREADS,
                    1,
                    1,
                );
            } else {
                let total_k = (BENCH_KV_POS + rows) as u32;
                let slab = FP8_PREFILL_SLAB_ROWS as u32;
                let mut ks = 0u32;
                while ks < total_k {
                    let kc = (total_k - ks).min(slab);
                    let dp = Fp8DequantParam {
                        start_row: ks,
                        n_rows: kc,
                        page_shift,
                        k_slice_off,
                        v_slice_off,
                    };
                    gpu_select_kernel(c, (*k_tbl).fp8_dequant_kv);
                    gpu_bind_buffer(c, 0, kv_buf, k_off);
                    gpu_bind_buffer(c, 1, kv_buf, v_off);
                    gpu_bind_buffer(c, 2, &raw const (*w).deq_k, 0);
                    gpu_bind_buffer(c, 3, &raw const (*w).deq_v, 0);
                    copy_param(c, 4, &dp);
                    gpu_run_kernel(c, kc, 1, 1, ROW_THREADS, 1, 1);

                    let sp = AttendSlabParam {
                        rows: rows as u32,
                        q_stride: (*w).q_stride as u32,
                        pos0: BENCH_KV_POS as u32,
                        k_start: ks,
                        k_count: kc,
                        is_first: u32::from(ks == 0),
                        is_last: u32::from(ks + kc == total_k),
                    };
                    gpu_select_kernel(c, (*k_tbl).attend_prefill_slab_rel);
                    gpu_bind_buffer(c, 0, &raw const (*w).q_hm, 0);
                    gpu_bind_buffer(c, 1, &raw const (*w).deq_k, 0);
                    gpu_bind_buffer(c, 2, &raw const (*w).deq_v, 0);
                    gpu_bind_buffer(c, 3, &raw const (*w).r_out, 0);
                    gpu_bind_buffer(c, 4, &raw const (*pl).rel_proj_t, 0);
                    gpu_bind_buffer(c, 5, &raw const (*w).sink, 0);
                    gpu_bind_buffer(c, 6, &raw const (*w).gate, 0);
                    gpu_bind_buffer(c, 7, &raw const (*w).attn_out, 0);
                    gpu_bind_buffer(c, 8, &raw const (*w).slab_ml, 0);
                    copy_param(c, 9, &sp);
                    gpu_run_kernel(
                        c,
                        q_tiles * (INK2_HEADS as u32),
                        1,
                        1,
                        PREFILL_THREADS,
                        1,
                        1,
                    );
                    ks += slab;
                }
            }
            return;
        }

        let use_multi = rows >= 2;
        let total_k = if is_global {
            BENCH_KV_POS + rows
        } else {
            super::INK2_WINDOW
        };
        let part_target = if !use_multi && !is_global {
            DECODE_SLIDE_PART_TARGET
        } else {
            DECODE_PART_TARGET
        };
        let nparts = (total_k.max(1) as u32)
            .div_ceil(part_target as u32)
            .clamp(1, MAX_DECODE_PARTS as u32) as c_int;
        let adp = AttendDecodeParam {
            rows: rows as u32,
            q_stride: (*w).q_stride as u32,
            pos0: BENCH_KV_POS as u32,
            ring_rows,
            window,
            nparts: nparts as u32,
            part_stride: MAX_DECODE_PARTS as u32,
            batched: 0,
            page_shift,
            k_slice_off,
            v_slice_off,
        };
        if use_multi {
            let row_chunks = (rows as u32).div_ceil(ATTEND_MULTI_ROWS as u32);
            gpu_select_kernel(
                c,
                if fp8 {
                    (*k_tbl).attend_part_fp8_rel_multi
                } else {
                    (*k_tbl).attend_part_rel_multi
                },
            );
            gpu_bind_buffer(c, 0, &raw const (*w).q_hm, 0);
            gpu_bind_buffer(c, 1, kv_buf, k_off);
            gpu_bind_buffer(c, 2, kv_buf, v_off);
            gpu_bind_buffer(c, 3, &raw const (*w).r_out, 0);
            gpu_bind_buffer(c, 4, &raw const (*pl).rel_proj_t, 0);
            gpu_bind_buffer(c, 5, &raw const (*w).part, 0);
            copy_param(c, 6, &adp);
            gpu_run_kernel(
                c,
                (INK2_HEADS as u32) * row_chunks,
                nparts as u32,
                1,
                DECODE_THREADS,
                1,
                1,
            );
        } else {
            gpu_select_kernel(
                c,
                if fp8 {
                    (*k_tbl).attend_part_fp8_rel
                } else {
                    (*k_tbl).attend_part_rel
                },
            );
            gpu_bind_buffer(c, 0, &raw const (*w).q_hm, 0);
            gpu_bind_buffer(c, 1, kv_buf, k_off);
            gpu_bind_buffer(c, 2, kv_buf, v_off);
            gpu_bind_buffer(c, 3, &raw const (*w).r_out, 0);
            gpu_bind_buffer(c, 4, &raw const (*pl).rel_proj_t, 0);
            gpu_bind_buffer(c, 5, &raw const (*w).kv_tgt, 0);
            gpu_bind_buffer(c, 6, &raw const (*w).part, 0);
            copy_param(c, 7, &adp);
            gpu_run_kernel(
                c,
                INK2_KV_HEADS as u32,
                nparts as u32,
                rows as u32,
                DECODE_THREADS,
                1,
                1,
            );
        }
        gpu_select_kernel(c, (*k_tbl).attend_combine);
        gpu_bind_buffer(c, 0, &raw const (*w).part, 0);
        gpu_bind_buffer(c, 1, &raw const (*w).sink, 0);
        gpu_bind_buffer(c, 2, &raw const (*w).gate, 0);
        gpu_bind_buffer(c, 3, &raw const (*w).attn_out, 0);
        copy_param(c, 4, &adp);
        gpu_run_kernel(c, INK2_HEADS as u32, rows as u32, 1, COMBINE_THREADS, 1, 1);
    }
}

/// Dispatches `route_topk` and (outside prefill) `moe_group_indirect` on GPU.
unsafe fn bench_encode_route_group(
    c: *mut GpuCommandBuffer,
    r: c_int,
    rows: c_int,
    is_prefill: bool,
) {
    // SAFETY: Caller supplies live command buffer and allocated scratch buffers.
    unsafe {
        let g = global();
        let w = &raw const (*pass_local()).work;
        let k_tbl = &raw const (*g).kernels;
        let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
        let rp = RouteParam {
            rows: rows as u32,
            experts: INK2_EXPERTS as u32,
            topk: INK2_TOPK as u32,
            scale: ROUTE_SCALE,
        };
        gpu_select_kernel(c, (*k_tbl).route_topk);
        gpu_bind_buffer(c, 0, &raw const (*w).route_logits, 0);
        gpu_bind_buffer(c, 1, &raw const (*pl).router_bias, 0);
        gpu_bind_buffer(c, 2, &raw const (*w).route_ids, 0);
        gpu_bind_buffer(c, 3, &raw const (*w).route_w, 0);
        copy_param(c, 4, &rp);
        gpu_run_kernel(c, rows as u32, 1, 1, ROUTE_THREADS, 1, 1);
        if !is_prefill {
            let dim4 = (INK2_DIM as u32) / VEC4_WIDTH;
            let gip = MoeGroupIndParam {
                rows: rows as u32,
                topk: INK2_TOPK as u32,
                gx13_mv: (INK2_W13_ROWS as u32).div_ceil(MOE_MV_ROWS_PER_TG as u32),
                gx2_mv: (INK2_DIM as u32).div_ceil(MOE_MV_ROWS_PER_TG as u32),
                gx13_mm: (INK2_W13_ROWS as u32).div_ceil(MOE_MM_TILE as u32),
                gx2_mm: (INK2_DIM as u32).div_ceil(MOE_MM_TILE as u32),
                gx_gather: dim4.div_ceil(COMBINE_THREADS),
            };
            gpu_select_kernel(c, (*k_tbl).moe_group_indirect);
            gpu_bind_buffer(c, 0, &raw const (*w).route_ids, 0);
            gpu_bind_buffer(c, 1, &raw const (*w).route_w, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).ptok, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).pw, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).tp, 0);
            gpu_bind_buffer(c, 5, &raw const (*w).tiles, 0);
            gpu_bind_buffer(c, 6, &raw const (*w).mm_tiles, 0);
            gpu_bind_buffer(c, 7, &raw const (*w).moe_indirect, 0);
            copy_param(c, 8, &gip);
            gpu_run_kernel(c, 1, 1, 1, ROUTE_THREADS, 1, 1);
        }
    }
}

/// Populates `work.tiles`, `ptok`, `pw`, and `tp` for synthetic MoE benchmarks.
unsafe fn bench_setup_moe_tiles(rows: c_int, unique_experts: c_int) -> c_int {
    // SAFETY: Caller sized workspace for at least `rows` rows before invoking.
    unsafe {
        let w = &raw const (*pass_local()).work;
        let rids = (*w).route_ids.ptr.cast::<u32>();
        let rw = (*w).route_w.ptr.cast::<f32>();
        for r in 0..rows {
            for k in 0..INK2_TOPK {
                let idx = (r as usize) * (INK2_TOPK as usize) + (k as usize);
                *rids.add(idx) = ((r * INK2_TOPK + k) % unique_experts) as u32;
                *rw.add(idx) = 1.0;
            }
        }
        inkling2_group_expert_tiles(
            rids,
            rw,
            rows,
            MOE_MM_GROUP_MAX,
            (*w).ptok.ptr.cast::<c_int>(),
            (*w).pw.ptr.cast::<f32>(),
            (*w).tp.ptr.cast::<c_int>(),
            (*w).tiles.ptr.cast::<Ink2MoeTile>(),
        )
    }
}

/// Benchmarks dense BF16 linears, fused projections, unembedding, and softcap.
unsafe fn bench_dense_linears() {
    // SAFETY: Workspace and resident dense weights are initialized before call.
    unsafe {
        let g = global();
        let w = &raw const (*pass_local()).work;
        eprintln!("\n=== Inkling-2-Mini Dense BF16 Linears ===");
        let lins = [
            LinBenchSpec {
                name: "wq         3072x2304",
                field: BenchLinField::Wq,
                input: &raw const (*w).q_in,
                output: &raw const (*w).q_raw,
                layer_base: 0,
                layer_count: INK2_PHYS_LAYERS,
            },
            LinBenchSpec {
                name: "wk         1024x2304",
                field: BenchLinField::Wk,
                input: &raw const (*w).q_in,
                output: &raw const (*w).k_raw,
                layer_base: 0,
                layer_count: INK2_PHYS_LAYERS,
            },
            LinBenchSpec {
                name: "wo         2304x3072",
                field: BenchLinField::Wo,
                input: &raw const (*w).attn_out,
                output: &raw const (*w).cur2,
                layer_base: 0,
                layer_count: INK2_PHYS_LAYERS,
            },
            LinBenchSpec {
                name: "router      128x2304",
                field: BenchLinField::Router,
                input: &raw const (*w).q_in,
                output: &raw const (*w).route_logits,
                layer_base: 0,
                layer_count: INK2_PHYS_LAYERS,
            },
            LinBenchSpec {
                name: "ctrl_q.dn    64x4608",
                field: BenchLinField::CtrlQDown,
                input: &raw const (*w).msg_cat,
                output: &raw const (*w).msg_g,
                layer_base: INK2_CORE_START,
                layer_count: INK2_CORE_LAYERS,
            },
        ];

        for spec in &lins {
            let mat = spec
                .field
                .select(&raw const (*g).layers[spec.layer_base as usize]);
            let wn = (*mat).n;
            let wk = (*mat).k;
            let bytes = f64::from(wn) * f64::from(wk) * BF16_BYTES;
            let run_lin = |rows: c_int, is_prefill: c_int| {
                bench_timed(spec.layer_count, |c, r| {
                    let l = (spec.layer_base + (r % spec.layer_count)) as usize;
                    let lw = spec.field.select(&raw const (*g).layers[l]);
                    run_bf16_linear(
                        c,
                        &raw const (*lw).w,
                        spec.input,
                        spec.output,
                        LinShape {
                            m: rows,
                            n: (*lw).n,
                            k: (*lw).k,
                            ldy: (*lw).n,
                            round: 1,
                            is_prefill,
                        },
                    );
                })
            };
            let t512 = run_lin(BENCH_PREFILL_ROWS, 1);
            let t1 = run_lin(1, 0);
            let t8 = run_lin(BENCH_VERIFY_ROWS, 0);
            let tflops = FMA_FLOPS * f64::from(BENCH_PREFILL_ROWS) * f64::from(wn) * f64::from(wk)
                / t512
                / FLOPS_PER_TFLOP;
            eprintln!(
                "{:<20} m=1: {:6.1} us ({:5.1} GB/s) | m=8: {:6.1} us ({:.2}x) | m=512: {:6.1} us ({:5.1} TFLOPS)",
                spec.name,
                t1 * US_PER_SEC,
                bytes / t1 / BYTES_PER_GB,
                t8 * US_PER_SEC,
                t8 / t1,
                t512 * US_PER_SEC,
                tflops,
            );
        }

        let qgrs_bytes = f64::from(QGRS_ROWS) * f64::from(INK2_DIM) * BF16_BYTES;
        let kv2_bytes = f64::from(2 * INK2_KV_DIM) * f64::from(INK2_DIM) * BF16_BYTES;
        let t_qgrs1 = bench_timed(INK2_PHYS_LAYERS, |c, r| {
            let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
            run_qgrs(c, pl, &raw const (*w).q_in, 1, 0);
        });
        let t_kv21 = bench_timed(INK2_PHYS_LAYERS, |c, r| {
            let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
            run_bf16_linear2(
                c,
                &Bf16Linear2Args {
                    a: &raw const (*pl).wk,
                    ya: &raw const (*w).k_raw,
                    b: &raw const (*pl).wv,
                    yb: &raw const (*w).v_raw,
                    x: &raw const (*w).q_in,
                    m: 1,
                    round: 1,
                    is_prefill: 0,
                },
            );
        });
        let t_qgrs8 = bench_timed(INK2_PHYS_LAYERS, |c, r| {
            let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
            run_qgrs(c, pl, &raw const (*w).q_in, BENCH_VERIFY_ROWS, 0);
        });
        let t_kv28 = bench_timed(INK2_PHYS_LAYERS, |c, r| {
            let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
            run_bf16_linear2(
                c,
                &Bf16Linear2Args {
                    a: &raw const (*pl).wk,
                    ya: &raw const (*w).k_raw,
                    b: &raw const (*pl).wv,
                    yb: &raw const (*w).v_raw,
                    x: &raw const (*w).q_in,
                    m: BENCH_VERIFY_ROWS,
                    round: 1,
                    is_prefill: 0,
                },
            );
        });
        let t_qgrs512 = bench_timed(INK2_PHYS_LAYERS, |c, r| {
            let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
            run_qgrs(c, pl, &raw const (*w).q_in, BENCH_PREFILL_ROWS, 1);
        });
        let qgrs_tflops =
            FMA_FLOPS * f64::from(BENCH_PREFILL_ROWS) * f64::from(QGRS_ROWS) * f64::from(INK2_DIM)
                / t_qgrs512
                / FLOPS_PER_TFLOP;
        eprintln!(
            "{:<20} m=1: {:6.1} us ({:5.1} GB/s) | m=8: {:6.1} us ({:.2}x) | m=512: {:6.1} us ({:5.1} TFLOPS)",
            "qgrs 6552x2304 (4w)",
            t_qgrs1 * US_PER_SEC,
            qgrs_bytes / t_qgrs1 / BYTES_PER_GB,
            t_qgrs8 * US_PER_SEC,
            t_qgrs8 / t_qgrs1,
            t_qgrs512 * US_PER_SEC,
            qgrs_tflops,
        );
        eprintln!(
            "{:<20} m=1: {:6.1} us ({:5.1} GB/s) | m=8: {:6.1} us ({:.2}x)",
            "wk+wv (2-way)",
            t_kv21 * US_PER_SEC,
            kv2_bytes / t_kv21 / BYTES_PER_GB,
            t_kv28 * US_PER_SEC,
            t_kv28 / t_kv21,
        );

        let unembed_bytes = f64::from(INK2_VOCAB) * f64::from(INK2_DIM) * BF16_BYTES;
        let run_softcap = |rows: c_int| {
            bench_timed(BENCH_HEAD_REPS, |c, _| {
                let sp = SoftcapParam {
                    rows: rows as u32,
                    vocab: INK2_VOCAB as u32,
                    stride: LOGITS_STRIDE as u32,
                    cap: LOGIT_SOFTCAP,
                };
                gpu_select_kernel(c, (*g).kernels.logit_softcap);
                gpu_bind_buffer(c, 0, &raw const (*w).logits, 0);
                copy_param(c, 1, &sp);
                gpu_run_kernel(
                    c,
                    (INK2_VOCAB as u32).div_ceil(ELEM_THREADS),
                    rows as u32,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );
            })
        };
        let t_un1 = bench_timed(BENCH_HEAD_REPS, |c, _| {
            run_unembed_softcap(c, &raw const (*w).q_in, 0, &raw const (*w).logits, 1, 0);
        });
        let t_sc1 = run_softcap(1);
        let t_un8 = bench_timed(BENCH_HEAD_REPS, |c, _| {
            run_unembed_softcap(
                c,
                &raw const (*w).q_in,
                0,
                &raw const (*w).logits,
                BENCH_VERIFY_ROWS,
                0,
            );
        });
        let t_sc8 = run_softcap(BENCH_VERIFY_ROWS);
        eprintln!(
            "{:<20} m=1: {:6.1} us ({:5.1} GB/s) | m=8: {:6.1} us ({:.2}x)",
            "unembed 200058x2304",
            t_un1 * US_PER_SEC,
            unembed_bytes / t_un1 / BYTES_PER_GB,
            t_un8 * US_PER_SEC,
            t_un8 / t_un1,
        );
        eprintln!(
            "{:<20} m=1: {:6.1} us | m=8: {:6.1} us",
            "logit_softcap",
            t_sc1 * US_PER_SEC,
            t_sc8 * US_PER_SEC,
        );
    }
}

/// Benchmarks NVFP4 and MXFP8 routed MoE experts for `m = 1`, `8`, and `512`.
unsafe fn bench_moe_layers(s: *const Ink2State) {
    // SAFETY: Caller verified every physical layer expert table is resident.
    unsafe {
        let w = &raw const (*pass_local()).work;
        eprintln!("\n=== Inkling-2-Mini Routed MoE ===");
        let nv_exp_bytes = f64::from(INK2_W13_ROWS) * f64::from(INK2_DIM) / NVFP4_PACK_DIV
            + f64::from(INK2_W13_ROWS) * f64::from(INK2_DIM / INK2_NVFP4_BLOCK)
            + f64::from(INK2_DIM) * f64::from(INK2_INTER) / NVFP4_PACK_DIV
            + f64::from(INK2_DIM) * f64::from(INK2_INTER / INK2_NVFP4_BLOCK);
        let mx_exp_bytes = f64::from(INK2_W13_ROWS) * f64::from(INK2_DIM)
            + f64::from(INK2_W13_ROWS) * f64::from(INK2_DIM / INK2_MXFP8_BLOCK)
            + f64::from(INK2_DIM) * f64::from(INK2_INTER)
            + f64::from(INK2_DIM) * f64::from(INK2_INTER / INK2_MXFP8_BLOCK);
        let moe_flops_per_tok = FMA_FLOPS
            * f64::from(INK2_TOPK)
            * (f64::from(INK2_W13_ROWS) * f64::from(INK2_DIM)
                + f64::from(INK2_DIM) * f64::from(INK2_INTER));

        let nt1 = bench_setup_moe_tiles(1, INK2_TOPK);
        let mut cfg = MoeBenchCfg {
            rows: 1,
            ntiles: nt1,
            run_mv: 1,
            run_mm: 0,
            layer_base: 0,
            layer_count: BENCH_NVFP4_LAYERS,
            state: s,
        };
        let t_nv1 = bench_timed(BENCH_NVFP4_LAYERS, |c, r| bench_encode_moe(c, r, cfg));
        cfg.layer_base = BENCH_NVFP4_LAYERS;
        cfg.layer_count = BENCH_MXFP8_LAYERS;
        let t_mx1 = bench_timed(BENCH_EXPERT_REPS, |c, r| bench_encode_moe(c, r, cfg));

        let nt8 = bench_setup_moe_tiles(BENCH_VERIFY_ROWS, BENCH_VERIFY_EXPERTS);
        cfg.rows = BENCH_VERIFY_ROWS;
        cfg.ntiles = nt8;
        cfg.layer_base = 0;
        cfg.layer_count = BENCH_NVFP4_LAYERS;
        let t_nv8 = bench_timed(BENCH_NVFP4_LAYERS, |c, r| bench_encode_moe(c, r, cfg));
        cfg.layer_base = BENCH_NVFP4_LAYERS;
        cfg.layer_count = BENCH_MXFP8_LAYERS;
        let t_mx8 = bench_timed(BENCH_EXPERT_REPS, |c, r| bench_encode_moe(c, r, cfg));

        let padded_tiles = BENCH_VERIFY_ROWS * INK2_TOPK;
        let tl = (*w).tiles.ptr.cast::<Ink2MoeTile>();
        for i in nt8..padded_tiles {
            *tl.add(i as usize) = Ink2MoeTile {
                expert: 0,
                start: 0,
                count: 0,
                pad: 0,
            };
        }
        cfg.ntiles = padded_tiles;
        cfg.layer_base = 0;
        cfg.layer_count = BENCH_NVFP4_LAYERS;
        let t_nv8_pad = bench_timed(BENCH_NVFP4_LAYERS, |c, r| bench_encode_moe(c, r, cfg));

        let nt512 = bench_setup_moe_tiles(BENCH_PREFILL_ROWS, INK2_EXPERTS);
        cfg.rows = BENCH_PREFILL_ROWS;
        cfg.ntiles = nt512;
        cfg.run_mv = 0;
        cfg.run_mm = 1;
        cfg.layer_base = 0;
        cfg.layer_count = BENCH_NVFP4_LAYERS;
        let t_nv512 = bench_timed(BENCH_NVFP4_LAYERS, |c, r| bench_encode_moe(c, r, cfg));
        cfg.layer_base = BENCH_NVFP4_LAYERS;
        cfg.layer_count = BENCH_MXFP8_LAYERS;
        let t_mx512 = bench_timed(BENCH_EXPERT_REPS, |c, r| bench_encode_moe(c, r, cfg));

        eprintln!(
            "NVFP4 MoE  m=1: {:6.1} us ({:5.1} GB/s) | m=8(36/64t): {:6.1} / {:6.1} us | m=512: {:6.1} us ({:5.1} TFLOPS)",
            t_nv1 * US_PER_SEC,
            (f64::from(INK2_TOPK) * nv_exp_bytes) / t_nv1 / BYTES_PER_GB,
            t_nv8 * US_PER_SEC,
            t_nv8_pad * US_PER_SEC,
            t_nv512 * US_PER_SEC,
            f64::from(BENCH_PREFILL_ROWS) * moe_flops_per_tok / t_nv512 / FLOPS_PER_TFLOP,
        );
        eprintln!(
            "MXFP8 MoE  m=1: {:6.1} us ({:5.1} GB/s) | m=8(36t):    {:6.1} us | m=512: {:6.1} us ({:5.1} TFLOPS)",
            t_mx1 * US_PER_SEC,
            (f64::from(INK2_TOPK) * mx_exp_bytes) / t_mx1 / BYTES_PER_GB,
            t_mx8 * US_PER_SEC,
            t_mx512 * US_PER_SEC,
            f64::from(BENCH_PREFILL_ROWS) * moe_flops_per_tok / t_mx512 / FLOPS_PER_TFLOP,
        );
    }
}

/// Benchmarks per-visit overhead kernels and sliding/global attention.
unsafe fn bench_overhead_and_attention(s: *const Ink2State) {
    // SAFETY: Caller prepared `s` and sized workspace for `BENCH_PREFILL_ROWS`.
    unsafe {
        let g = global();
        let w = &raw const (*pass_local()).work;
        let fp8_flag = (*g).opt.family.inkling2.fp8_kv;
        eprintln!("\n=== Inkling-2-Mini Overhead & Attention (fp8_kv={fp8_flag}) ===");

        let measure_suite = |rows: c_int, is_prefill: bool| {
            let pf = c_int::from(is_prefill);
            let t_ar = bench_timed(BENCH_SMALL_REPS, |c, r| {
                let pl = &raw const (*g).layers[(1 + (r % (INK2_PHYS_LAYERS - 1))) as usize];
                run_attn_res(
                    c,
                    &AttnResArgs {
                        blocks: &raw const (*w).blk,
                        partial: &raw const (*w).cur,
                        queries: &raw const (*pl).attn_query,
                        q_off: 0,
                        out: &raw const (*w).attn_in,
                        rows,
                        block_stride: (*w).cap_rows,
                        nblocks: BENCH_ATTN_RES_BLOCKS,
                        nqueries: 1,
                        out_stride: (*w).cap_rows,
                    },
                );
            });
            let t_rn = bench_timed(BENCH_SMALL_REPS, |c, r| {
                let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
                run_rmsnorm(
                    c,
                    &raw const (*w).attn_in,
                    0,
                    &raw const (*pl).mlp_norm,
                    &raw const (*w).q_in,
                    rows,
                    1,
                );
            });
            let t_mg = bench_timed(BENCH_MSG_VISITS, |c, r| {
                let pl =
                    &raw const (*g).layers[(INK2_CORE_START + (r % INK2_CORE_LAYERS)) as usize];
                run_msg_gate(
                    c,
                    &MsgGateArgs {
                        h: &raw const (*w).attn_in,
                        h_off: 0,
                        m: &raw const (*w).msg,
                        m_off: 0,
                        ctrl: &raw const (*pl).ctrl_q,
                        out: &raw const (*w).msg_gated,
                        rows,
                        is_prefill: pf,
                    },
                );
            });
            let t_scv = bench_timed(BENCH_SMALL_REPS, |c, r| {
                let pl = &raw const (*g).layers[(r % INK2_PHYS_LAYERS) as usize];
                run_sconv_static(
                    c,
                    &raw const (*w).cur2,
                    &raw const (*pl).mlp_sconv_w,
                    &raw const (*w).cur,
                    INK2_DIM,
                    &SconvRingRef {
                        state: s,
                        visit: r % INK2_TOTAL_LAYERS,
                        sub_off: CONV_MLP_OFF,
                        kind: SCONV_KIND_MLP,
                        rows,
                        pos0: BENCH_KV_POS,
                        batched: 0,
                    },
                );
            });
            let t_qr = bench_timed(BENCH_SMALL_REPS, |c, r| {
                bench_encode_qkvr_rel(c, r, rows, s);
            });
            let t_rg = bench_timed(BENCH_SMALL_REPS, |c, r| {
                bench_encode_route_group(c, r, rows, is_prefill);
            });
            let t_as = bench_timed(BENCH_SLIDE_VISITS, |c, r| {
                bench_encode_attend(c, r, rows, is_prefill, false, s);
            });
            let t_ag = bench_timed(BENCH_GLOBAL_VISITS, |c, r| {
                bench_encode_attend(c, r, rows, is_prefill, true, s);
            });
            [t_ar, t_rn, t_mg, t_scv, t_qr, t_rg, t_as, t_ag]
        };

        let m1 = measure_suite(1, false);
        let m512 = measure_suite(BENCH_PREFILL_ROWS, true);
        let labels = [
            "attn_res(1q)",
            "rmsnorm",
            "msg_gate(1 ctrl)",
            "sconv_static 2304",
            "qkvr_prep+rel_bias",
            "route_topk+group",
            "attend slide@1024",
            "attend global@1536",
        ];
        for ((label, t1), t512) in labels.iter().zip(m1).zip(m512) {
            eprintln!(
                "{label:<20} m=1: {:6.1} us | m=512: {:6.1} us",
                t1 * US_PER_SEC,
                t512 * US_PER_SEC,
            );
        }
    }
}

/// Benchmarks Inkling-2-Mini kernels on real model weights and prints per-stage
/// timings, bandwidth, TFLOPS, and full-pass measurements.
pub(super) unsafe extern "C" fn ink2_run_bench() {
    // SAFETY: Runs sequentially on a loaded Inkling-2-Mini instance with resident experts.
    unsafe {
        let g = global();
        ensure_work(BENCH_PREFILL_ROWS, BENCH_VERIFY_ROWS);
        let mut s = ink2_state_new().cast::<Ink2State>();
        state_prepare_write(s, 0, BENCH_KV_POS + BENCH_PREFILL_ROWS);

        for l in 0..INK2_PHYS_LAYERS {
            let mut generation = 0u64;
            if expert_store_layer_is_reachable((*g).experts_store, l, &raw mut generation) == 0 {
                die_msg("--bench requires all Inkling-2-Mini experts to fit in memory");
            }
            hold_layer_if_needed(l);
            refresh_layer_table(l, generation);
        }

        bench_dense_linears();
        bench_moe_layers(s);
        bench_overhead_and_attention(s);

        eprintln!("\n=== Inkling-2-Mini Full Forward (pos=512) ===");
        let mut toks = [0 as c_int; BENCH_PREFILL_ROWS as usize];
        for (i, tok) in toks.iter_mut().enumerate() {
            *tok = BENCH_TOK_BASE + ((i as c_int) % BENCH_TOK_MOD);
        }
        let pos0: c_int = 0;
        let state_ptr = &raw mut s;
        run_forward(&ForwardArgs {
            states: state_ptr,
            tokens: toks.as_ptr(),
            pos: &raw const pos0,
            rows: BENCH_PREFILL_ROWS,
            batched: 0,
            is_prefill: 1,
            logits_mode: LOGITS_MODE_LAST,
            rem_after: 0,
            stop_visit: INK2_TOTAL_LAYERS,
            skip_global: 0,
            wait: ptr::null(),
        });

        let gpu = (*g).gpu;
        let pos1 = BENCH_PREFILL_ROWS;
        let mut g0 = gpu_times(gpu).busy_seconds;
        let mut w0 = monotonic_seconds();
        for i in 0..BENCH_DECODE_STEPS {
            let p = pos1 + i;
            run_forward(&ForwardArgs {
                states: state_ptr,
                tokens: toks.as_ptr().add(i as usize),
                pos: &raw const p,
                rows: 1,
                batched: 0,
                is_prefill: 0,
                logits_mode: LOGITS_MODE_LAST,
                rem_after: 0,
                stop_visit: INK2_TOTAL_LAYERS,
                skip_global: 0,
                wait: ptr::null(),
            });
        }
        let w1 = (monotonic_seconds() - w0) / f64::from(BENCH_DECODE_STEPS);
        let g1 = (gpu_times(gpu).busy_seconds - g0) / f64::from(BENCH_DECODE_STEPS);

        g0 = gpu_times(gpu).busy_seconds;
        w0 = monotonic_seconds();
        for _ in 0..BENCH_VERIFY_STEPS {
            let p = pos1;
            run_forward(&ForwardArgs {
                states: state_ptr,
                tokens: toks.as_ptr(),
                pos: &raw const p,
                rows: BENCH_VERIFY_ROWS,
                batched: 0,
                is_prefill: 0,
                logits_mode: LOGITS_MODE_ALL,
                rem_after: 0,
                stop_visit: INK2_TOTAL_LAYERS,
                skip_global: 0,
                wait: ptr::null(),
            });
        }
        let w8 = (monotonic_seconds() - w0) / f64::from(BENCH_VERIFY_STEPS);
        let g8 = (gpu_times(gpu).busy_seconds - g0) / f64::from(BENCH_VERIFY_STEPS);

        g0 = gpu_times(gpu).busy_seconds;
        w0 = monotonic_seconds();
        let p512 = BENCH_PREFILL_ROWS;
        run_forward(&ForwardArgs {
            states: state_ptr,
            tokens: toks.as_ptr(),
            pos: &raw const p512,
            rows: BENCH_PREFILL_ROWS,
            batched: 0,
            is_prefill: 1,
            logits_mode: LOGITS_MODE_LAST,
            rem_after: 0,
            stop_visit: INK2_TOTAL_LAYERS,
            skip_global: 0,
            wait: ptr::null(),
        });
        let w512 = monotonic_seconds() - w0;
        let g512 = gpu_times(gpu).busy_seconds - g0;

        let mut toks1024 = [0 as c_int; PREFILL_CHUNK as usize];
        for (i, tok) in toks1024.iter_mut().enumerate() {
            *tok = BENCH_TOK_BASE + ((i as c_int) % BENCH_TOK_MOD);
        }
        let p1024 = BENCH_PREFILL_ROWS;
        ensure_work(PREFILL_CHUNK, BENCH_VERIFY_ROWS);
        g0 = gpu_times(gpu).busy_seconds;
        w0 = monotonic_seconds();
        run_forward(&ForwardArgs {
            states: state_ptr,
            tokens: toks1024.as_ptr(),
            pos: &raw const p1024,
            rows: PREFILL_CHUNK,
            batched: 0,
            is_prefill: 1,
            logits_mode: LOGITS_MODE_LAST,
            rem_after: 0,
            stop_visit: INK2_TOTAL_LAYERS,
            skip_global: 0,
            wait: ptr::null(),
        });
        let w1024 = monotonic_seconds() - w0;
        let g1024 = gpu_times(gpu).busy_seconds - g0;

        eprintln!(
            "m=1   wall {:6.2} ms (gpu {:6.2} ms) -> {:6.1} tok/s",
            w1 * MS_PER_SEC,
            g1 * MS_PER_SEC,
            1.0 / w1,
        );
        eprintln!(
            "m=8   wall {:6.2} ms (gpu {:6.2} ms) -> {:.2}x m=1",
            w8 * MS_PER_SEC,
            g8 * MS_PER_SEC,
            w8 / w1,
        );
        eprintln!(
            "m=512 wall {:6.2} ms (gpu {:6.2} ms, sync gap {:5.2} ms) -> {:6.1} tok/s",
            w512 * MS_PER_SEC,
            g512 * MS_PER_SEC,
            (w512 - g512) * MS_PER_SEC,
            f64::from(BENCH_PREFILL_ROWS) / w512,
        );
        eprintln!(
            "m=1024 wall {:5.2} ms (gpu {:6.2} ms, sync gap {:5.2} ms) -> {:6.1} tok/s",
            w1024 * MS_PER_SEC,
            g1024 * MS_PER_SEC,
            (w1024 - g1024) * MS_PER_SEC,
            f64::from(PREFILL_CHUNK) / w1024,
        );

        let n_d = inkling2_mtp_active_drafts();
        if n_d > 0 {
            let pl = pass_local();
            let mut drafts = [0 as c_int; INK2_MTP_MAX_DRAFTS as usize];
            inkling2_mtp_propose(
                gpu,
                (*g).work_slot,
                &raw mut (*pl).work.mtp,
                &raw const (*s).mtp,
                &raw const (*g).embed_w,
                &raw const (*g).embed_norm,
                &raw const (*g).unembed_w,
                toks[0],
                pos1,
                drafts.as_mut_ptr(),
                n_d,
                &raw mut (*pl).last_committed,
                model_sync,
            );
            g0 = gpu_times(gpu).busy_seconds;
            w0 = monotonic_seconds();
            for &tok in toks.iter().take(BENCH_MTP_STEPS as usize) {
                inkling2_mtp_propose(
                    gpu,
                    (*g).work_slot,
                    &raw mut (*pl).work.mtp,
                    &raw const (*s).mtp,
                    &raw const (*g).embed_w,
                    &raw const (*g).embed_norm,
                    &raw const (*g).unembed_w,
                    tok,
                    pos1,
                    drafts.as_mut_ptr(),
                    n_d,
                    &raw mut (*pl).last_committed,
                    model_sync,
                );
            }
            let wm = (monotonic_seconds() - w0) / f64::from(BENCH_MTP_STEPS);
            let gm = (gpu_times(gpu).busy_seconds - g0) / f64::from(BENCH_MTP_STEPS);
            eprintln!(
                "mtp propose({n_d}) wall {:6.2} ms (gpu {:6.2} ms)",
                wm * MS_PER_SEC,
                gm * MS_PER_SEC,
            );
        }

        held_release_all();
        ink2_state_free(s.cast::<ModelState>());
    }
}
