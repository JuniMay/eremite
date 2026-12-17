//! Metal compute kernel dispatch, attention, MoE routing, Engram lookup,
//! prefix capture, replay, prefill, DSpark drafting, and verification for
//! DeepSeek V4.1 Flash.

use core::ffi::{c_int, c_void};
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::{AtomicU8, Ordering};

use crate::base::{die_msg, is_shutdown_requested, monotonic_seconds};
use crate::bytes::PassRows;
use crate::engine::expert_store::{
    EXPERT_STORE_PARTS, ExpertPlace, ExpertStoreCounts, credit_prompt_routes,
    expert_store_has_slot, expert_store_read_and_wait, expert_store_resize_in_prompt,
};
use crate::engine::pass::{PassWait, pass_wait, pass_wait_group};
use crate::engine::runtime::stream_prefill_chunk_done;
use crate::gpu::{Buf, GpuCommandBuffer, gpu_times};
use crate::memory::{
    MemoryAccountAdmission, memory_host_alloc_required, memory_host_free, memory_release,
    memory_wait_for_claim,
};
use crate::platform::threads::ThreadsPriority;
use crate::traits::MoePassGuard;

use super::ops;
use super::prediction::{
    self, DISTANCES, ForecastRows, ReadPlanner, distant_budget, router_score, track_predictions,
};
use super::prefill::{PrefillPrune, PromptAhead, PruneParams, prefill_prune_plan};
use super::state::{
    AMAX, AO, APART, ASC, ATGT, BLK, CAND, CK, CS, DEROW, DHS, DLOG, DMF, DSEL, DTOK, EC, EROW, ES,
    ETAB, FAST_RT, GL, GP, GPR, H1, HS, IK, IMG, INDIRECT, IW, K_act_quant, K_argmax,
    K_attend_combine, K_attend_combine_batch, K_attend_m, K_attend_scores, K_attend_scores_batch,
    K_attend_values, K_attend_values_batch, K_attn_out, K_attn_out_batch, K_cand_topk, K_compress,
    K_copy_keys, K_copy_rows, K_embed, K_engram_gate, K_engram_rows, K_gather_mxfp4, K_gg_gather,
    K_gg_head1, K_gg_head4, K_gg_head8, K_hc_mean, K_hc_mix, K_hc_post, K_hc_pre_norm, K_index_key,
    K_index_score, K_index_topk, K_kv_window, K_kv_window_batch, K_markov, K_mm_bf16, K_mm_fp8,
    K_moe_combine, K_moe_down, K_moe_down_g, K_moe_down_m, K_moe_parts, K_moe_parts_m, K_moe_up,
    K_moe_up_g, K_moe_up_m_q, K_mv_bf16, K_mv_bf16_3, K_mv_fp8, K_mv_fp8_3, K_mv_fp8_hc_post,
    K_mvm_bf16, K_mvm_bf16_3, K_mvm_fp8, K_mvm_fp8_3, K_mvm_fp8_8, K_mvm_fp8_8_3,
    K_mvm_fp8_hc_post, K_q_rope, K_resolve_expert_groups, K_resolve_experts_row, K_rmsnorm,
    K_route, K_swiglu, K_x_bf16, KV, KWTGT, LAT, LAYER_ADDRS, MA, MAINH, MF, MH, MHH, MXA, MXN,
    MXQ, O, OA, PART, PARTS, PC, PR, PT, PTOK, PW, Q, QA, QI, QR, QRQ, RT, SC, SEL, SHG, SHH, SHO,
    SHU, SUB_READ, TILES, TP, WIN, X, XB, XP, XQ, active, all_logits, begin_ds_cmd,
    begin_ds_detached, bind, bound, bounded, bounded_first, cand_words, ced_active, ced_compact,
    ced_first, cs_base, cs_comp, decode_gpu_s, decode_rows, decode_s, decode_stats,
    deepseek_continue_at, deepseek_snapshot_free, draft_norm, draft_ptr, ds_opt, embed_t, event,
    expert_stats, experts_store, final_norm, forward_info, gk_ptr, gpu, head, head_q6, held,
    held_layers, held_release, history, keep_clock, layer_addr_gen, layer_ptr, logits, main_norm,
    main_proj, markov_embed, markov_head, model_commit, model_sync, model_wait_signal, ngram,
    nrows, opt, other_passes, pending_rows, phase_s, prefill_chunk, prefill_layer, prefill_n,
    prefill_prune_active, prefill_prune_end, prefill_rows, prefill_stats, prefix_capture,
    prefix_drings, prefix_taps, prompt_pass, read_wait_per_read, replay_first, replay_keep,
    replay_margin, replaying, request_capacity, ring_rows, route_from, route_id, route_step,
    route_steps, row_pos, row_scratch, row_state, saved_bytes, sc_rows, small_rows,
    state_prepare_write, state_slot, step_layer_fast, stream_floats, sub_count, sub_layer,
    sub_pass, sub_row, verify_history, verifying, work_capacity, work_slot, zeros,
};
// Engram finishes before attention. The routed experts run after attention
// has consumed both buffers. These aliases follow shared workspace resizes.
use super::state::{O as EKV, Q as EX, Q as YK};
use super::traits_impl::{DeepSeekStore, live_engine_model_mut};
use super::types::{
    AHEAD, ATT_CHUNKS, Att, AttTarget, BATCH_ROWS, BLOCK, Batch, CAND_LAYER, CAND_TOP, CopyParams,
    DECODER_FIRST_LAYER, DIM, DRAFT_EXPERTS, DRAFT_TOPK, DRAFTS, DeepSeekForwardInfo, EMPTY_BUF,
    ENCODER_LAST_LAYER, ENGRAM_DIM, ENGRAM_ROWS, ETAB_STRIDE, EXPERTS, EngramScaleTask,
    ExpertGroup, ExpertRef, FEW, Groups, HC, HEAD_DIM, HEADS, HISTORY_LEN, IDX_DIM, IDX_HEADS,
    IDX_TOPK, IMAGE_TOKEN, INDIRECT_WORDS_PER_LAYER, INFLIGHT, INTER, IndexParams, KEEP,
    KERNEL_ROWS, KvWinTarget, LAYERS, LINEAR_MOD, Layer, LayerExpertAddr, Lin, MB, MIX,
    MV_HC_POST_MAX_M, MV_ROWS_PER_TG, MV_WIDE_FP8_ROWS_PER_TG, Mm, MoeTile, Mv, Mvm, NEAR_MISSES,
    OGROUPS, ORANK, PREDICT, PRUNE_ROWS, PrefixCapture, Prod, QB_ROWS, QRANK, ROUTER_NORM_EPS,
    ROUTER_WEIGHT_SCALE, ROW_ETAB_BYTES, RT_ROW_INTS, RT_WEIGHT_OFFSET, ResolveParams, RouteParams,
    Routing, Rows, STREAM_BYTES, SUB_KEEP, Snapshot, State, TARGET, TOPK, VOCAB, WINDOW, Win,
    empty_cmd,
};
use super::vision::image_row;

/// Maximum K-split factor explored by [`mv_params`].
const MV_MAX_SPLIT: u32 = 8;
/// Target threadgroup count used by [`mv_params`] when growing `split`.
const MV_TARGET_TGS: u64 = 1024;
/// Minimum K elements per 16-wide chunk required in each split lane.
const MV_MIN_SPLIT_CHUNKS: u32 = 64;
/// Row alignment multiple for `mm_fp8` input staging (`XB`).
const MM_FP8_ROW_ALIGN: u32 = 128;
/// Column tile width for `mm_fp8` and `mm_bf16`.
const MM_TILE_N: u32 = 64;
/// Row tile height for `mm_bf16`.
const MM_BF16_TILE_M: u32 = 64;
/// Maximum number of matrices fused in a single [`products`] call.
const MAX_PRODUCTS: usize = 3;
/// FP8 block scale tile size (rows and columns per scale entry).
const FP8_SCALE_BLOCK: usize = 32;
/// Small-batch threshold above which FP8 multi-row uses 8-row wide kernels.
const FP8_WIDE_MIN_ROWS: c_int = 4;
/// Scale-row byte width per Engram entry (8 bytes).
const ENGRAM_SCALE_BYTES: u32 = 8;
/// Second Engram layer index inside the backbone.
const ENGRAM_SECOND_LAYER: c_int = 14;
/// First Engram layer index inside the backbone.
const ENGRAM_FIRST_LAYER: c_int = 1;
/// Candidate block size in compressed ratio-1 positions.
const CAND_BLOCK_TOKENS: c_int = 8;
/// Minimum prompt rows triggering layer-0 bulk read-ahead during embedding.
const EMBED_PREFETCH_MIN_ROWS: c_int = 256;
/// Maximum `(row, slot)` pairs packed into one [`ExpertGroup`] tile.
const EXPERT_GROUP_CAP: u32 = 4;
/// Number of `float` slots per row reserved in `PARTS` (`DIM * 8`).
const PARTS_ROW_SLOTS: usize = 8;
/// Byte count of one row's routing dump (`TOPK` ids + padding + weights = 12 words).
const DUMP_ROUTE_BYTES: usize = 48;
/// Maximum keep-array length inside [`substitute`].
const SUB_KEEP_CAP: usize = 8;
/// Tile size in pairs for native MXFP4 grouped prefill MoE.
const MOE_TILE_MXFP4: c_int = 32;
/// Tile size in pairs for GGUF grouped prefill MoE.
const MOE_TILE_GGUF: c_int = 64;
/// Number of frequency-pair bytes per draft row step in `cs_base` (`32 * 8`).
const DRAFT_CS_ROW_BYTES: usize = 32 * 8;
/// Bit shift packing expert ID into `build_expert_groups` sort keys.
const PAIR_KEY_EXPERT_SHIFT: u32 = 12;
/// Bit shift packing row index into `build_expert_groups` sort keys.
const PAIR_KEY_ROW_SHIFT: u32 = 4;
/// Bit mask extracting the row index from a packed pair key.
const PAIR_KEY_ROW_MASK: u32 = 0xff;
/// Bit mask extracting the slot index from a packed pair key.
const PAIR_KEY_SLOT_MASK: u32 = 0x0f;
/// Bitmask for origin-code cyclic shift from `ExpertPlace` / tally order to `route_from`.
const ROUTE_FROM_MOD: usize = 5;
/// Cyclic offset converting tally index (`0` SSD .. `4` sub) to `route_from` (`0` mem .. `4` SSD).
const ROUTE_FROM_SHIFT: usize = 4;
/// Input width divisor for `x_bf16` conversion threadgroups.
const X_BF16_COLS_PER_TG: u32 = 256;
/// Number of bytes per FP32 scalar.
const F32_BYTES: usize = size_of::<f32>();
/// Number of bytes per BF16 scalar.
const BF16_BYTES: usize = size_of::<u16>();
/// Number of router head slices in `hc_mix` first reduction grid.
const HC_MIX_GRID_X: u32 = 16;
/// Elements processed per threadgroup in `K_embed`, `K_act_quant`, `K_swiglu`, `K_hc_post`.
const VEC_ELEMS_PER_TG: u32 = 256;

/// Arguments for a single [`linear`] matrix multiplication dispatch.
#[derive(Clone, Copy)]
pub(super) struct LinearArgs {
    /// Weight matrix descriptor.
    pub w: *const Lin,
    /// Number of input rows.
    pub m: c_int,
    /// Input activation buffer.
    pub input: *const Buf,
    /// Byte offset into `input`.
    pub in_off: usize,
    /// Input row stride in FP32 elements.
    pub lda: u32,
    /// Output activation buffer.
    pub out: *const Buf,
    /// Byte offset into `out`.
    pub out_off: usize,
    /// Output row stride in FP32 elements.
    pub ldy: u32,
    /// Non-zero rounds outputs to BF16 precision.
    pub round: c_int,
}

/// Arguments for [`hc_mix`] hyper-connection mix and pre-norm dispatch.
#[derive(Clone, Copy)]
pub(super) struct HcMixArgs {
    /// Active row count.
    pub m: c_int,
    /// Input residual streams buffer.
    pub h: *const Buf,
    /// Byte offset into `h`.
    pub h_off: usize,
    /// Target transformer layer.
    pub y: *const Layer,
    /// `true` for FFN mixes, `false` for attention mixes.
    pub ffn: bool,
    /// Destination buffer for computed mixes.
    pub mix: *const Buf,
    /// Byte offset into `mix`.
    pub mix_off: usize,
    /// Prior mix buffer applied to collapse `h` into `X`/`XQ`.
    pub pre: *const Buf,
    /// Byte offset into `pre`.
    pub pre_off: usize,
    /// Optional output buffer for residual FFN input prediction (`XP`), or null.
    pub xp: *const Buf,
}

/// Arguments for single-row decode attention [`attend_one`].
#[derive(Clone, Copy)]
pub(super) struct AttendOneArgs {
    /// Query buffer.
    pub q: *const Buf,
    /// Byte offset into `q`.
    pub q_off: usize,
    /// Sliding-window key ring buffer.
    pub ring: *const Buf,
    /// Compressed KV page-address buffer (or `ring` for window-only layers).
    pub comp: *const Buf,
    /// Indexer top-k selection buffer.
    pub sel: *const Buf,
    /// Byte offset into `sel`.
    pub sel_off: usize,
    /// Learned attention sink logits buffer.
    pub sink: *const Buf,
    /// RoPE `(cos, sin)` angle table buffer.
    pub cs: *const Buf,
    /// Byte offset into `cs`.
    pub cs_off: usize,
    /// Output attention buffer.
    pub o: *const Buf,
    /// Byte offset into `o`.
    pub o_off: usize,
    /// Per-row attention parameter record.
    pub at: *const Att,
}

/// Arguments for fused [`linear_hc_post`] projection and residual-stream expansion.
#[derive(Clone, Copy)]
pub(super) struct LinearHcPostArgs {
    /// Projection weight matrix (`wo_b`).
    pub w: *const Lin,
    /// Active row count.
    pub m: c_int,
    /// Input activation buffer (`OA`).
    pub input: *const Buf,
    /// Byte offset into `input`.
    pub in_off: usize,
    /// Input row stride in floats.
    pub lda: u32,
    /// Hyper-connection post-mix buffer (`MA`).
    pub mix: *const Buf,
    /// Residual input stream buffer (`HS` or `DHS`).
    pub res: *const Buf,
    /// Byte offset into `res`.
    pub res_off: usize,
    /// Destination post-attention stream buffer (`H1`).
    pub out: *const Buf,
}

/// Policy knobs for [`routed_rows`].
#[derive(Clone, Copy)]
pub(super) struct RoutedRowsArgs {
    /// Predictions per row read ahead when `full_ahead(m)` is false.
    pub ahead: c_int,
    /// Maximum in-flight read-aheads passed to `read_ahead_rows`.
    pub inflight: c_int,
    /// Enables cache-prior expert substitution (`--substitute`).
    pub approx: bool,
    /// Enables early ready-layer commit and two-wave split overlap.
    pub may_split: bool,
}

/// Arguments for [`substitute`] cache-prior expert replacement on one row.
struct SubstituteArgs<'a> {
    /// Expert cache layer index.
    cl: c_int,
    /// Layer descriptor providing router biases.
    y: *const Layer,
    /// Router logits for this row.
    z: *const f32,
    /// Candidate expert count (`EXPERTS` or `DRAFT_EXPERTS`).
    n: c_int,
    /// Selected expert IDs modified in place.
    idx: *mut c_int,
    /// Selected routing weights modified in place.
    wts: *mut f32,
    /// Number of selected experts (`TOPK` or `DRAFT_TOPK`).
    k: c_int,
    /// Optional atomic flags of experts read anyway by another row in the batch.
    read: Option<&'a [AtomicU8; EXPERTS as usize]>,
    /// Non-zero selects the vision-language router bias (`gate_bias_vl`).
    vl: c_int,
}

/// Arguments for [`build_expert_groups`] tile packing.
struct ExpertGroupArgs<'a> {
    /// Cache layer index.
    l: c_int,
    /// Destination byte offset in `ETAB`.
    eo: usize,
    /// Batch row count.
    m: c_int,
    /// Routed experts per row.
    topk: c_int,
    /// Routing table integer pointer (`RT`).
    rt: *const c_int,
    /// Routing table float pointer (`RT`).
    rw: *const f32,
    /// Optional per-expert readiness slice (`0` waiting, `1` ready).
    ready: Option<&'a [u8; EXPERTS as usize]>,
    /// Required readiness value when `ready` is `Some`.
    want: u8,
}

/// Arguments for [`forward`] top-level execution.
struct ForwardArgs {
    /// Input token IDs.
    tokens: *const c_int,
    /// Number of tokens in this call.
    n: c_int,
    /// Starting global sequence position.
    pos: c_int,
    /// Optional prefix snapshot capture position, or `-1`.
    prefix_pos: c_int,
    /// Destination rolling buffer for prefix capture, or null.
    prefix_dst: *mut u8,
    /// Forces prompt prefill path even for a single token.
    prompt: bool,
    /// Optional cooperative wait checked before each prefill batch's routed experts.
    wait: *const PassWait,
}

/// Writes `len` bytes from `src` to file descriptor `fd`, aborting with `msg` on failure.
unsafe fn write_fd_or_die(fd: c_int, src: *const c_void, len: usize, msg: &str) {
    // SAFETY: Caller supplies an open writable descriptor and `len` readable bytes at `src`.
    if unsafe { libc::write(fd, src, len) } < 0 {
        die_msg(msg);
    }
}

/// Returns the lowest token position visible to sliding-window attention at `(layer, pos)`.
///
/// CED restricts decoder layers (`>= 20`) from `ced_first`; bounded replay restricts all
/// layers from `bounded_first`.
#[inline]
pub(super) unsafe fn window_lower(layer: c_int, pos: u32) -> u32 {
    // SAFETY: Single engine thread reads active replay and CED globals.
    unsafe {
        let ced = if ced_active != 0 && layer >= ENCODER_LAST_LAYER && pos >= ced_first {
            ced_first
        } else {
            0
        };
        if bounded != 0 && bounded_first > ced {
            bounded_first
        } else {
            ced
        }
    }
}

/// Computes single-row matrix-vector split parameters for weight matrix `w`.
pub(super) unsafe fn mv_params(w: *const Lin, round: c_int) -> Mv {
    // SAFETY: Caller supplies a valid initialized `Lin`.
    unsafe {
        let n = (*w).n as u32;
        let k = (*w).k as u32;
        let group = (*w).group as u32;
        let mut split = 1u32;
        while split < MV_MAX_SPLIT
            && u64::from(n) * u64::from(split) / u64::from(MV_ROWS_PER_TG) < MV_TARGET_TGS
            && k / 16 / (split * 2) >= MV_MIN_SPLIT_CHUNKS
        {
            split *= 2;
        }
        Mv {
            n,
            k,
            group_rows: if group != 0 { group } else { n },
            group_k: if group != 0 { k } else { 0 },
            round: round as u32,
            split,
        }
    }
}

/// Multiplies `m` rows of `input` by up to three matrices of identical dtype, `k`, and split.
///
/// For prompt-sized ungrouped FP8 matrices, converts `input` to BF16 once in `XB` and runs
/// all products inside a balanced concurrent parallel group. For small batches wider than
/// [`KERNEL_ROWS`], splits into concurrent register-bounded segments.
pub(super) unsafe fn products(
    c: *mut GpuCommandBuffer,
    p: &[Prod],
    m: c_int,
    input: *const Buf,
    in_off: usize,
    lda: u32,
    round: c_int,
) {
    let count = p.len();
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        if !small_rows(m) {
            let w0 = p[0].w;
            let mut shared_fp8 = count > 1 && !(*w0).s.obj.is_null() && (*w0).group == 0;
            for item in &p[1..] {
                if !shared_fp8 {
                    break;
                }
                let w = item.w;
                shared_fp8 = !(*w).s.obj.is_null() && (*w).group == 0 && (*w).k == (*w0).k;
            }
            if shared_fp8 {
                let k = (*w0).k as u32;
                let m_u32 = m as u32;
                let m_pad = m_u32.next_multiple_of(MM_FP8_ROW_ALIGN);
                if (m_pad as usize) * (k as usize) * BF16_BYTES > XB.size {
                    die_msg(&format!("products: {m} rows of {k}"));
                }
                let klm = [k, lda, m_pad];
                ops::gpu_select_kernel(c, K_x_bf16);
                ops::gpu_bind_buffer(c, 0, input, in_off);
                ops::gpu_bind_buffer(c, 1, &raw const XB, 0);
                ops::gpu_copy_bytes(c, 2, klm.as_ptr().cast::<c_void>(), size_of::<[u32; 3]>());
                ops::gpu_run_kernel(c, [k / X_BF16_COLS_PER_TG, m_u32, 1], [64, 1, 1]);
                let tiles_m = m_u32.div_ceil(MM_FP8_ROW_ALIGN);
                ops::parallel_group(c, |pc| {
                    for item in p {
                        let w = item.w;
                        let mp = Mm {
                            m: m_u32,
                            n: (*w).n as u32,
                            k: (*w).k as u32,
                            round: round as u32,
                            lda: (*w).k as u32,
                            ldy: item.ldy,
                        };
                        ops::gpu_select_kernel(pc, K_mm_fp8);
                        ops::gpu_bind_buffer(pc, 0, &raw const (*w).w, 0);
                        ops::gpu_bind_buffer(pc, 1, &raw const (*w).s, 0);
                        ops::gpu_bind_buffer(pc, 2, &raw const XB, 0);
                        ops::gpu_bind_buffer(pc, 3, item.out, item.off);
                        ops::gpu_copy_bytes(
                            pc,
                            4,
                            (&raw const mp).cast::<c_void>(),
                            size_of::<Mm>(),
                        );
                        let tiles_n = ((*w).n as u32).div_ceil(MM_TILE_N);
                        ops::gpu_run_kernel(pc, [tiles_n * tiles_m, 1, 1], [128, 1, 1]);
                    }
                });
                return;
            }
            let all_bf16 = count > 1 && p.iter().all(|item| (*item.w).s.obj.is_null());
            ops::parallel_group_if(c, all_bf16, |pc| {
                for item in p {
                    linear(
                        pc,
                        LinearArgs {
                            w: item.w,
                            m,
                            input,
                            in_off,
                            lda,
                            out: item.out,
                            out_off: item.off,
                            ldy: item.ldy,
                            round,
                        },
                    );
                }
            });
            return;
        }
        if m > KERNEL_ROWS {
            ops::parallel_group(c, |pc| {
                let mut first = 0;
                while first < m {
                    let rows = (m - first).min(KERNEL_ROWS);
                    let mut part = [p[0]; MAX_PRODUCTS];
                    for (j, item) in p.iter().enumerate() {
                        part[j] = *item;
                        part[j].off += (first as usize) * (item.ldy as usize) * F32_BYTES;
                    }
                    products(
                        pc,
                        &part[..count],
                        rows,
                        input,
                        in_off + (first as usize) * (lda as usize) * F32_BYTES,
                        lda,
                        round,
                    );
                    first += KERNEL_ROWS;
                }
            });
            return;
        }
        let q = Mvm {
            mv: mv_params(p[0].w, round),
            m: m as u32,
            lda,
            ldy: p[0].ldy,
        };
        let mut rows = [[0u32; 2]; MAX_PRODUCTS];
        let mut width = 0u32;
        let fp8 = !(*p[0].w).s.obj.is_null();
        let one = count == 1;
        let fp8_wide = fp8 && m > FP8_WIDE_MIN_ROWS;
        let kernel = if m == 1 {
            match (fp8, one) {
                (true, true) => K_mv_fp8,
                (true, false) => K_mv_fp8_3,
                (false, true) => K_mv_bf16,
                (false, false) => K_mv_bf16_3,
            }
        } else if fp8_wide {
            if one { K_mvm_fp8_8 } else { K_mvm_fp8_8_3 }
        } else if fp8 {
            if one { K_mvm_fp8 } else { K_mvm_fp8_3 }
        } else if one {
            K_mvm_bf16
        } else {
            K_mvm_bf16_3
        };
        ops::gpu_select_kernel(c, kernel);
        let rows_per_tg = if fp8_wide {
            MV_WIDE_FP8_ROWS_PER_TG
        } else {
            MV_ROWS_PER_TG
        };
        for (j, item) in p.iter().enumerate() {
            let w = item.w;
            if mv_params(w, round).split != q.mv.split {
                die_msg("products of different splits");
            }
            let wn = (*w).n as u32;
            rows[j][0] = wn;
            rows[j][1] = item.ldy;
            let tgs = (wn * q.mv.split).div_ceil(rows_per_tg);
            width = width.max(tgs);
            let j_i = j as c_int;
            ops::gpu_bind_buffer(
                c,
                if j != 0 { 3 * j_i + 2 } else { 0 },
                &raw const (*w).w,
                0,
            );
            if fp8 {
                ops::gpu_bind_buffer(
                    c,
                    if j != 0 { 3 * j_i + 3 } else { 1 },
                    &raw const (*w).s,
                    0,
                );
            }
            ops::gpu_bind_buffer(c, if j != 0 { 3 * j_i + 4 } else { 3 }, item.out, item.off);
        }
        ops::gpu_bind_buffer(c, 2, input, in_off);
        ops::gpu_copy_bytes(
            c,
            4,
            (&raw const q).cast::<c_void>(),
            if m == 1 {
                size_of::<Mv>()
            } else {
                size_of::<Mvm>()
            },
        );
        if !one {
            ops::gpu_copy_bytes(
                c,
                11,
                rows.as_ptr().cast::<c_void>(),
                count * size_of::<[u32; 2]>(),
            );
        }
        ops::gpu_run_kernel(c, [width, count as u32, 1], [256, 1, 1]);
    }
}

/// Computes `y = x W^T` for `args.m` rows, handling grouped FP8 (`wo_a`) and BF16 matrices.
pub(super) unsafe fn linear(c: *mut GpuCommandBuffer, args: LinearArgs) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        if small_rows(args.m) {
            let prod = [Prod {
                w: args.w,
                out: args.out,
                off: args.out_off,
                ldy: args.ldy,
            }];
            products(
                c,
                &prod,
                args.m,
                args.input,
                args.in_off,
                args.lda,
                args.round,
            );
            return;
        }
        let w = args.w;
        let wn = (*w).n;
        let wk = (*w).k;
        let groups = if (*w).group != 0 { wn / (*w).group } else { 1 };
        let n = wn / groups;
        let fp8 = !(*w).s.obj.is_null();
        let m_u32 = args.m as u32;
        let m_pad = m_u32.next_multiple_of(MM_FP8_ROW_ALIGN);
        let grp_xb = (m_pad as usize) * (wk as usize) * BF16_BYTES;
        if fp8 && grp_xb > XB.size {
            die_msg(&format!("linear: {} rows of {wk}", args.m));
        }
        if fp8 {
            let max_g = ((XB.size / grp_xb) as c_int).clamp(1, groups);
            let tiles_n = (n as u32).div_ceil(MM_TILE_N);
            let tiles_m = m_u32.div_ceil(MM_FP8_ROW_ALIGN);
            let mut g = 0;
            while g < groups {
                let gb = (groups - g).min(max_g) as u32;
                let p = Mm {
                    m: m_u32,
                    n: n as u32,
                    k: wk as u32,
                    round: args.round as u32,
                    lda: wk as u32,
                    ldy: args.ldy,
                };
                let row0 = (g as usize) * (n as usize);
                let x = args.in_off + (g as usize) * (wk as usize) * F32_BYTES;
                let klm = [wk as u32, args.lda, m_pad];
                ops::gpu_select_kernel(c, K_x_bf16);
                ops::gpu_bind_buffer(c, 0, args.input, x);
                ops::gpu_bind_buffer(c, 1, &raw const XB, 0);
                ops::gpu_copy_bytes(c, 2, klm.as_ptr().cast::<c_void>(), size_of::<[u32; 3]>());
                ops::gpu_run_kernel(c, [(wk as u32) / X_BF16_COLS_PER_TG, m_u32, gb], [64, 1, 1]);
                ops::gpu_select_kernel(c, K_mm_fp8);
                ops::gpu_bind_buffer(c, 0, &raw const (*w).w, row0 * (wk as usize));
                ops::gpu_bind_buffer(
                    c,
                    1,
                    &raw const (*w).s,
                    (row0 / FP8_SCALE_BLOCK) * ((wk as usize) / FP8_SCALE_BLOCK),
                );
                ops::gpu_bind_buffer(c, 2, &raw const XB, 0);
                ops::gpu_bind_buffer(c, 3, args.out, args.out_off + row0 * F32_BYTES);
                ops::gpu_copy_bytes(c, 4, (&raw const p).cast::<c_void>(), size_of::<Mm>());
                ops::gpu_run_kernel(c, [tiles_n * tiles_m, gb, 1], [128, 1, 1]);
                g += max_g;
            }
            return;
        }
        let tiles_n = (n as u32).div_ceil(MM_TILE_N);
        let tiles_m = m_u32.div_ceil(MM_BF16_TILE_M);
        for g in 0..groups {
            let p = Mm {
                m: m_u32,
                n: n as u32,
                k: wk as u32,
                round: args.round as u32,
                lda: args.lda,
                ldy: args.ldy,
            };
            let row0 = (g as usize) * (n as usize);
            let x = args.in_off + (g as usize) * (wk as usize) * F32_BYTES;
            ops::gpu_select_kernel(c, K_mm_bf16);
            ops::gpu_bind_buffer(c, 0, &raw const (*w).w, row0 * (wk as usize) * BF16_BYTES);
            ops::gpu_bind_buffer(c, 2, args.input, x);
            ops::gpu_bind_buffer(c, 3, args.out, args.out_off + row0 * F32_BYTES);
            ops::gpu_copy_bytes(c, 4, (&raw const p).cast::<c_void>(), size_of::<Mm>());
            ops::gpu_run_kernel(c, [tiles_n * tiles_m, 1, 1], [128, 1, 1]);
        }
    }
}

/// Projects `m` normalized rows in `X` into vocabulary logits in `y`.
pub(super) unsafe fn head_out(c: *mut GpuCommandBuffer, m: c_int, y: *const Buf) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        if head_q6.obj.is_null() {
            linear(
                c,
                LinearArgs {
                    w: &raw const head,
                    m,
                    input: &raw const X,
                    in_off: 0,
                    lda: DIM as u32,
                    out: y,
                    out_off: 0,
                    ldy: VOCAB as u32,
                    round: 0,
                },
            );
            return;
        }
        ops::parallel_group_if(c, m > KERNEL_ROWS, |pc| {
            let mut first = 0;
            while first < m {
                let n = (m - first).min(KERNEL_ROWS) as u32;
                let kernel = if n == 1 {
                    K_gg_head1
                } else if n <= 4 {
                    K_gg_head4
                } else {
                    K_gg_head8
                };
                ops::gpu_select_kernel(pc, kernel);
                ops::gpu_bind_buffer(pc, 0, &raw const head_q6, 0);
                ops::gpu_bind_buffer(
                    pc,
                    1,
                    &raw const X,
                    (first as usize) * (DIM as usize) * F32_BYTES,
                );
                ops::gpu_bind_buffer(pc, 2, y, (first as usize) * (VOCAB as usize) * F32_BYTES);
                ops::gpu_copy_bytes(pc, 3, (&raw const n).cast::<c_void>(), size_of::<u32>());
                ops::gpu_run_kernel(pc, [(VOCAB as u32) / MV_ROWS_PER_TG, 1, 1], [256, 1, 1]);
                first += KERNEL_ROWS;
            }
        });
    }
}

/// Quantizes `n` FP32 activation elements in `input` to FP8-rounded FP32 in `out`.
pub(super) unsafe fn quant(c: *mut GpuCommandBuffer, input: *const Buf, out: *const Buf, n: usize) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        ops::gpu_select_kernel(c, K_act_quant);
        ops::gpu_bind_buffer(c, 0, input, 0);
        ops::gpu_bind_buffer(c, 1, out, 0);
        ops::gpu_run_kernel(
            c,
            [(n / VEC_ELEMS_PER_TG as usize) as u32, 1, 1],
            [256, 1, 1],
        );
    }
}

/// Copies `copy.count` 512-element rows between ring/linear buffers using kernel `k`.
unsafe fn copy_rows(
    c: *mut GpuCommandBuffer,
    src: *const Buf,
    src_off: usize,
    dst: *const Buf,
    dst_off: usize,
    copy: CopyParams,
    k: c_int,
) {
    if copy.count == 0 {
        return;
    }
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        ops::gpu_select_kernel(c, k);
        ops::gpu_bind_buffer(c, 0, src, src_off);
        ops::gpu_bind_buffer(c, 1, dst, dst_off);
        ops::gpu_copy_bytes(
            c,
            2,
            (&raw const copy).cast::<c_void>(),
            size_of::<CopyParams>(),
        );
        ops::gpu_run_kernel(c, [2, copy.count, 1], [256, 1, 1]);
    }
}

/// Computes hyper-connection mixes for attention or FFN and collapses `h` into `X` and `XQ`.
pub(super) unsafe fn hc_mix(c: *mut GpuCommandBuffer, args: HcMixArgs) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let res = u32::from(!args.xp.is_null());
        let y = args.y;
        ops::gpu_select_kernel(c, K_hc_mix);
        ops::gpu_bind_buffer(
            c,
            0,
            if args.ffn {
                &raw const (*y).hc_ffn_fn
            } else {
                &raw const (*y).hc_attn_fn
            },
            0,
        );
        ops::gpu_bind_buffer(c, 1, args.h, args.h_off);
        ops::gpu_bind_buffer(c, 2, &raw const PART, 0);
        ops::gpu_run_kernel(c, [HC_MIX_GRID_X, args.m as u32, 1], [256, 1, 1]);

        ops::gpu_select_kernel(c, K_hc_pre_norm);
        ops::gpu_bind_buffer(c, 0, args.h, args.h_off);
        ops::gpu_bind_buffer(c, 1, args.pre, args.pre_off);
        ops::gpu_bind_buffer(
            c,
            2,
            if args.ffn {
                &raw const (*y).ffn_norm
            } else {
                &raw const (*y).attn_norm
            },
            0,
        );
        ops::gpu_bind_buffer(c, 3, &raw const X, 0);
        ops::gpu_bind_buffer(c, 4, &raw const XQ, 0);
        ops::gpu_bind_buffer(c, 5, &raw const PART, 0);
        ops::gpu_bind_buffer(
            c,
            6,
            if args.ffn {
                &raw const (*y).hc_ffn_scale
            } else {
                &raw const (*y).hc_attn_scale
            },
            0,
        );
        ops::gpu_bind_buffer(
            c,
            7,
            if args.ffn {
                &raw const (*y).hc_ffn_base
            } else {
                &raw const (*y).hc_attn_base
            },
            0,
        );
        ops::gpu_bind_buffer(c, 8, args.mix, args.mix_off);
        ops::gpu_copy_bytes(c, 11, (&raw const res).cast::<c_void>(), size_of::<u32>());
        if !args.xp.is_null() {
            ops::gpu_bind_buffer(c, 9, &raw const (*y).ffn_norm, 0);
            ops::gpu_bind_buffer(c, 10, args.xp, 0);
        }
        ops::gpu_run_kernel(c, [args.m as u32, 2, 1], [1024, 1, 1]);
    }
}

/// Collapses residual streams `h` with `mix` and applies RMSNorm weight `w` into `X` and `XQ`.
unsafe fn hc_pre_norm(
    c: *mut GpuCommandBuffer,
    m: c_int,
    h: *const Buf,
    h_off: usize,
    mix: *const Buf,
    mix_off: usize,
    w: *const Buf,
) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        ops::gpu_select_kernel(c, K_hc_pre_norm);
        ops::gpu_bind_buffer(c, 0, h, h_off);
        ops::gpu_bind_buffer(c, 1, mix, mix_off);
        ops::gpu_bind_buffer(c, 2, w, 0);
        ops::gpu_bind_buffer(c, 3, &raw const X, 0);
        ops::gpu_bind_buffer(c, 4, &raw const XQ, 0);
        ops::gpu_run_kernel(c, [m as u32, 1, 1], [1024, 1, 1]);
    }
}

/// Computes the 24 Engram table row indices for both Engram layers and advances `history`.
unsafe fn engram_hash(token: c_int, pos: c_int, rows: *mut [[i64; ENGRAM_ROWS as usize]; 2]) {
    // SAFETY: `ngram.map` covers valid token IDs and `history` points to 3 live `i32` slots.
    unsafe {
        let mut t = [0i64; 4];
        let dead = token < 0;
        let pad = i64::from(ngram.pad);
        t[0] = if dead {
            pad
        } else {
            i64::from(*ngram.map.add(token as usize))
        };
        let mut stop = dead;
        for (s, slot) in t.iter_mut().enumerate().skip(1) {
            let prev = *history.add(s - 1);
            stop |= pos < s as c_int || prev < 0;
            *slot = if stop { pad } else { i64::from(prev) };
        }
        for e in 0..2usize {
            let mut roll = t[0].wrapping_mul(ngram.multipliers[e * 4]);
            for (i, &tok) in t.iter().enumerate().skip(1) {
                roll ^= tok.wrapping_mul(ngram.multipliers[e * 4 + i]);
                for h in 0..8usize {
                    let prime = ngram.primes[(e * 3 + i - 1) * 8 + h];
                    let off = ngram.offsets[e * 24 + (i - 1) * 8 + h];
                    (*rows)[e][(i - 1) * 8 + h] = roll % prime + off;
                }
            }
        }
        *history.add(2) = *history.add(1);
        *history.add(1) = *history;
        *history = if dead { -1 } else { t[0] as i32 };
    }
}

/// Worker function reading Engram scale rows in parallel with Engram code rows.
extern "C" fn read_engram_scales_task(ctx: *mut c_void) {
    // SAFETY: `engram_read` keeps `EngramScaleTask` and buffers alive until group wait finishes.
    unsafe {
        let t = &*ctx.cast::<EngramScaleTask>();
        ops::io_read_rows(t.fd, t.off, ENGRAM_SCALE_BYTES, t.rows, t.count, t.dst);
    }
}

/// Reads the `m` tokens' quantized code and scale rows for Engram table `e` (`0` or `1`).
pub(super) unsafe fn engram_read(
    e: c_int,
    rows: *const [[i64; ENGRAM_ROWS as usize]; 2],
    m: c_int,
    codes: *mut u8,
    scales: *mut u8,
) {
    // SAFETY: Caller supplies `m` row index matrices and sized `codes`/`scales` buffers.
    unsafe {
        let y = layer_ptr(if e != 0 {
            ENGRAM_SECOND_LAYER
        } else {
            ENGRAM_FIRST_LAYER
        });
        let count = m * ENGRAM_ROWS;
        let mut stack_r = [0i64; (FEW * ENGRAM_ROWS) as usize];
        let r = if m <= FEW {
            stack_r.as_mut_ptr()
        } else {
            ops::xmalloc((count as usize) * size_of::<i64>()).cast::<i64>()
        };
        let e_idx = e as usize;
        let per = ENGRAM_ROWS as usize;
        for i in 0..m as usize {
            ptr::copy_nonoverlapping((*rows.add(i))[e_idx].as_ptr(), r.add(i * per), per);
        }
        let mut task = EngramScaleTask {
            fd: (*y).e_scales.fd,
            off: (*y).e_scales.off,
            rows: r.cast_const(),
            count,
            dst: scales,
        };
        let g = ops::threads_group_new();
        let priority = if m <= FEW {
            ThreadsPriority::Interactive
        } else {
            ThreadsPriority::Initiated
        };
        ops::threads_async(
            g,
            priority,
            (&raw mut task).cast::<c_void>(),
            read_engram_scales_task,
        );
        ops::io_read_rows(
            (*y).e_codes.fd,
            (*y).e_codes.off,
            ENGRAM_DIM as u32,
            r.cast_const(),
            count,
            codes,
        );
        ops::threads_group_wait(g);
        ops::threads_group_free(g);
        if m > FEW {
            libc::free(r.cast::<c_void>());
        }
    }
}

/// Returns the byte offset of `b.row` inside residual stream buffer `HS`.
#[inline(always)]
fn hs_off(b: &Batch) -> usize {
    (b.row as usize) * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize)
}

/// Returns the byte offset of `b.row` inside FFN mix buffer `MF`.
#[inline(always)]
fn mf_off(b: &Batch) -> usize {
    (b.row as usize) * (MIX as usize) * F32_BYTES
}

/// Applies the Engram dequantization, projection, and residual gate for layer `l` (`1` or `14`).
unsafe fn engram(c: *mut GpuCommandBuffer, b: &Batch, l: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let e = usize::from(l == ENGRAM_SECOND_LAYER);
        let m = b.m;
        let ec_buf = (&raw const EC).cast::<Buf>().add(e);
        let es_buf = (&raw const ES).cast::<Buf>().add(e);
        ops::gpu_select_kernel(c, K_engram_rows);
        ops::gpu_bind_buffer(
            c,
            0,
            ec_buf,
            (b.row as usize) * (ENGRAM_ROWS as usize) * (ENGRAM_DIM as usize),
        );
        ops::gpu_bind_buffer(
            c,
            1,
            es_buf,
            (b.row as usize) * (ENGRAM_ROWS as usize) * (ENGRAM_SCALE_BYTES as usize),
        );
        ops::gpu_bind_buffer(c, 2, &raw const EX, 0);
        ops::gpu_run_kernel(
            c,
            [
                ((m * ENGRAM_ROWS * ENGRAM_DIM) as u32) / VEC_ELEMS_PER_TG,
                1,
                1,
            ],
            [256, 1, 1],
        );
        let y = layer_ptr(l);
        linear(
            c,
            LinearArgs {
                w: &raw const (*y).e_wkv,
                m,
                input: &raw const EX,
                in_off: 0,
                lda: (ENGRAM_ROWS * ENGRAM_DIM) as u32,
                out: &raw const EKV,
                out_off: 0,
                ldy: ((HC + 1) * DIM) as u32,
                round: 1,
            },
        );
        ops::gpu_select_kernel(c, K_engram_gate);
        ops::gpu_bind_buffer(c, 0, &raw const HS, hs_off(b));
        ops::gpu_bind_buffer(c, 1, &raw const EKV, 0);
        ops::gpu_bind_buffer(c, 2, &raw const (*y).e_qk, 0);
        ops::gpu_bind_buffer(c, 3, &raw const IMG, b.row as usize);
        ops::gpu_run_kernel(c, [HC as u32, m as u32, 1], [1024, 1, 1]);
    }
}

/// Returns whether `m` rows use full two-layer decode read-ahead scheduling.
#[inline]
unsafe fn full_ahead(m: c_int) -> bool {
    // SAFETY: Single engine thread reads `prompt_pass` and `opt`.
    unsafe { prompt_pass == 0 && (m == 1 || (small_rows(m) && ds_opt().substitute <= 0.0)) }
}

/// Returns whether layer `l` predicts experts from the pre-attention residual input `XP`.
#[inline]
unsafe fn need_residual_pred(m: c_int, l: c_int) -> bool {
    // SAFETY: Single engine thread reads `opt` and `step_layer_fast`.
    unsafe {
        let fast = *(&raw const step_layer_fast).cast::<u8>().add(l as usize);
        full_ahead(m) && !(opt.routes_fd < 0 && fast != 0)
    }
}

/// Computes router logits from pre-attention residual input `XP` (and top-k when tracing routes).
unsafe fn predict_residual(c: *mut GpuCommandBuffer, m: c_int, l: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let y = layer_ptr(l);
        linear(
            c,
            LinearArgs {
                w: &raw const (*y).gate,
                m,
                input: &raw const XP,
                in_off: 0,
                lda: DIM as u32,
                out: &raw const GPR,
                out_off: 0,
                ldy: EXPERTS as u32,
                round: 0,
            },
        );
        if opt.routes_fd < 0 {
            return;
        }
        let r = [
            Routing {
                lg: &raw const GPR,
                lg_off: 0,
                y,
                out: &raw const PC,
                off: 0,
                k: KEEP as u32,
                stride: PREDICT as u32,
                weighted: 0,
            },
            Routing {
                lg: &raw const GPR,
                lg_off: 0,
                y,
                out: &raw const PT,
                off: 0,
                k: PREDICT as u32,
                stride: PREDICT as u32,
                weighted: 0,
            },
        ];
        let count = if m == 1 { 2 } else { 1 };
        route_top(c, m, &r[..count], 0);
    }
}

/// Selects each row's top `KEEP` experts on the CPU from residual router logits `GPR` into `PC`.
unsafe fn forecast_keep(m: c_int, l: c_int) {
    // SAFETY: `GPR`, `PC`, and `L[l].gate_bias` are host-visible mapped buffers.
    unsafe {
        let bias = (*layer_ptr(l)).gate_bias.ptr.cast::<f32>();
        for r in 0..m as usize {
            let lg = GPR.ptr.cast::<f32>().add(r * (EXPERTS as usize));
            let mut key = [0.0f32; EXPERTS as usize];
            for (t, slot) in key.iter_mut().enumerate() {
                *slot = router_score(*lg.add(t)) + *bias.add(t);
            }
            let pc = PC.ptr.cast::<c_int>().add(r * (PREDICT as usize));
            for k in 0..KEEP as usize {
                let mut best = 0usize;
                for t in 1..EXPERTS as usize {
                    if key[t] > key[best] {
                        best = t;
                    }
                }
                *pc.add(k) = best as c_int;
                key[best] = f32::NEG_INFINITY;
            }
        }
    }
}

/// Dispatches single-row chunked sparse attention (`scores`, `values`, `combine`).
pub(super) unsafe fn attend_one(c: *mut GpuCommandBuffer, args: AttendOneArgs) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let chunk_pairs = (ATT_CHUNKS as u32).div_ceil(2);
        ops::gpu_select_kernel(c, K_attend_scores);
        ops::gpu_bind_buffer(c, 0, args.q, args.q_off);
        ops::gpu_bind_buffer(c, 1, args.ring, 0);
        ops::gpu_bind_buffer(c, 2, args.comp, 0);
        ops::gpu_bind_buffer(c, 3, args.sel, args.sel_off);
        ops::gpu_bind_buffer(c, 4, args.cs, args.cs_off);
        ops::gpu_bind_buffer(c, 5, &raw const ASC, 0);
        ops::gpu_bind_buffer(c, 6, &raw const AMAX, 0);
        ops::gpu_copy_bytes(c, 7, args.at.cast::<c_void>(), size_of::<Att>());
        ops::gpu_run_kernel(c, [(HEADS as u32) / 4, chunk_pairs, 1], [512, 1, 1]);

        ops::gpu_select_kernel(c, K_attend_values);
        ops::gpu_bind_buffer(c, 0, args.ring, 0);
        ops::gpu_bind_buffer(c, 1, args.comp, 0);
        ops::gpu_bind_buffer(c, 2, args.sel, args.sel_off);
        ops::gpu_bind_buffer(c, 3, &raw const ASC, 0);
        ops::gpu_bind_buffer(c, 4, &raw const AMAX, 0);
        ops::gpu_bind_buffer(c, 5, &raw const APART, 0);
        ops::gpu_copy_bytes(c, 6, args.at.cast::<c_void>(), size_of::<Att>());
        ops::gpu_run_kernel(c, [(HEADS as u32) / 16 * 2, chunk_pairs, 1], [512, 1, 1]);

        ops::gpu_select_kernel(c, K_attend_combine);
        ops::gpu_bind_buffer(c, 0, &raw const APART, 0);
        ops::gpu_bind_buffer(c, 1, &raw const AMAX, 0);
        ops::gpu_bind_buffer(c, 2, args.sink, 0);
        ops::gpu_bind_buffer(c, 3, args.o, args.o_off);
        ops::gpu_bind_buffer(c, 4, args.sel, args.sel_off);
        ops::gpu_copy_bytes(c, 5, args.at.cast::<c_void>(), size_of::<Att>());
        ops::gpu_run_kernel(c, [HEADS as u32, 2, 1], [128, 1, 1]);
    }
}

/// Dispatches batched decode/verify attention over `m` [`AttTarget`] records at `ATGT` slot `slot`.
unsafe fn attend_batch(c: *mut GpuCommandBuffer, slot: c_int, m: c_int, sink: *const Buf) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let toff = (slot as usize) * (FEW as usize) * size_of::<AttTarget>();
        let chunk_pairs = (ATT_CHUNKS as u32).div_ceil(2);
        let m_u32 = m as u32;
        ops::gpu_select_kernel(c, K_attend_scores_batch);
        ops::gpu_bind_buffer(c, 0, &raw const ATGT, toff);
        ops::gpu_bind_buffer(c, 1, &raw const ASC, 0);
        ops::gpu_bind_buffer(c, 2, &raw const AMAX, 0);
        ops::gpu_run_kernel(c, [(HEADS as u32) / 4, chunk_pairs, m_u32], [512, 1, 1]);

        ops::gpu_select_kernel(c, K_attend_values_batch);
        ops::gpu_bind_buffer(c, 0, &raw const ATGT, toff);
        ops::gpu_bind_buffer(c, 1, &raw const ASC, 0);
        ops::gpu_bind_buffer(c, 2, &raw const AMAX, 0);
        ops::gpu_bind_buffer(c, 3, &raw const APART, 0);
        ops::gpu_run_kernel(
            c,
            [(HEADS as u32) / 16 * 2, chunk_pairs, m_u32],
            [512, 1, 1],
        );

        ops::gpu_select_kernel(c, K_attend_combine_batch);
        ops::gpu_bind_buffer(c, 0, &raw const ATGT, toff);
        ops::gpu_bind_buffer(c, 1, &raw const APART, 0);
        ops::gpu_bind_buffer(c, 2, &raw const AMAX, 0);
        ops::gpu_bind_buffer(c, 3, sink, 0);
        ops::gpu_run_kernel(c, [HEADS as u32, 2, m_u32], [128, 1, 1]);
    }
}

/// Runs window KV write, KV compression, index selection, sparse attention, and inverse RoPE
/// for `m` contiguous rows of one sequence starting at `pos`.
pub(super) unsafe fn attend_rows(
    c: *mut GpuCommandBuffer,
    l: c_int,
    m: c_int,
    pos: c_int,
    r0: c_int,
    srow: c_int,
) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let y = layer_ptr(l);
        let src = layer_ptr((*y).src);
        let ring_cap = ring_rows();
        let pending_cap = pending_rows();
        let packed_opt = ds_opt().packed_state_rows != 0;
        let packed = u32::from((*y).ratio != 0 && packed_opt);
        let cs = if (*y).ratio != 0 {
            &raw const cs_comp
        } else {
            &raw const cs_base
        };
        let p32 = pos as u32;
        let m_u32 = m as u32;
        let win = if m == 1 {
            &raw const (*y).ring
        } else {
            &raw const WIN
        };
        let kv_addrs = if !bound.is_null() {
            &raw const (*bound).kv.gpu_addrs
        } else {
            win
        };
        let base = if m == 1 {
            0
        } else if pos >= WINDOW - 1 {
            (pos - (WINDOW - 1)) as u32
        } else {
            0
        };
        let modulus = if m == 1 { ring_cap as u32 } else { LINEAR_MOD };
        let x = (r0 as usize) * (DIM as usize) * F32_BYTES;
        let q = (r0 as usize) * (HEADS as usize) * (HEAD_DIM as usize) * F32_BYTES;
        ops::parallel_group_if(c, m > 1, |pc| {
            if m > 1 {
                copy_rows(
                    pc,
                    &raw const (*y).ring,
                    0,
                    &raw const WIN,
                    0,
                    CopyParams {
                        first: base,
                        count: p32 - base,
                        src_base: 0,
                        src_mod: ring_cap as u32,
                        dst_base: base,
                        dst_mod: modulus,
                    },
                    K_copy_keys,
                );
            }
            let wp = Win {
                pos: p32,
                base,
                modulus,
            };
            ops::gpu_select_kernel(pc, K_kv_window);
            ops::gpu_bind_buffer(
                pc,
                0,
                &raw const KV,
                (r0 as usize) * (HEAD_DIM as usize) * F32_BYTES,
            );
            ops::gpu_bind_buffer(pc, 1, &raw const (*y).kv_norm, 0);
            ops::gpu_bind_buffer(pc, 2, cs, 0);
            ops::gpu_bind_buffer(pc, 3, win, 0);
            ops::gpu_copy_bytes(pc, 4, (&raw const wp).cast::<c_void>(), size_of::<Win>());
            ops::gpu_run_kernel(pc, [m_u32, 1, 1], [512, 1, 1]);
        });

        let visible = if (*y).ratio != 0 {
            (pos + m) / (*y).ratio
        } else {
            0
        };
        if (*y).kv_source != 0 {
            let row2 = 2 * (HEAD_DIM as usize) * F32_BYTES;
            let half = (pending_cap as usize) * (HEAD_DIM as usize) * F32_BYTES;
            let mut g0 = p32;
            let mut groups = m_u32;
            if (*y).ratio == 2 {
                let comp_prods = [
                    Prod {
                        w: &raw const (*y).c_wkv,
                        out: &raw const CK,
                        off: row2,
                        ldy: HEAD_DIM as u32,
                    },
                    Prod {
                        w: &raw const (*y).c_wgate,
                        out: &raw const CS,
                        off: row2,
                        ldy: HEAD_DIM as u32,
                    },
                ];
                products(c, &comp_prods, m, &raw const X, x, DIM as u32, 0);
                g0 = p32 & !1u32;
                groups = (p32 + m_u32 - g0) / 2;
                if groups != 0 {
                    let in_copy = CopyParams {
                        first: if pos >= 2 { p32 - 2 } else { 0 },
                        count: if pos >= 2 { 2 } else { p32 },
                        src_base: 0,
                        src_mod: pending_cap as u32,
                        dst_base: p32.wrapping_sub(2),
                        dst_mod: LINEAR_MOD,
                    };
                    ops::parallel_group(c, |pc| {
                        copy_rows(
                            pc,
                            &raw const (*y).cstate,
                            0,
                            &raw const CK,
                            0,
                            in_copy,
                            K_copy_rows,
                        );
                        copy_rows(
                            pc,
                            &raw const (*y).cstate,
                            half,
                            &raw const CS,
                            0,
                            in_copy,
                            K_copy_rows,
                        );
                    });
                }
                let w = m.min(pending_cap) as u32;
                let out_copy = CopyParams {
                    first: p32 + m_u32 - w,
                    count: w,
                    src_base: p32.wrapping_sub(2),
                    src_mod: LINEAR_MOD,
                    dst_base: 0,
                    dst_mod: pending_cap as u32,
                };
                ops::parallel_group(c, |pc| {
                    copy_rows(
                        pc,
                        &raw const CK,
                        0,
                        &raw const (*y).cstate,
                        0,
                        out_copy,
                        K_copy_rows,
                    );
                    copy_rows(
                        pc,
                        &raw const CS,
                        0,
                        &raw const (*y).cstate,
                        half,
                        out_copy,
                        K_copy_rows,
                    );
                });
            } else {
                linear(
                    c,
                    LinearArgs {
                        w: &raw const (*y).c_wkv,
                        m,
                        input: &raw const X,
                        in_off: x,
                        lda: DIM as u32,
                        out: &raw const CK,
                        out_off: row2,
                        ldy: HEAD_DIM as u32,
                        round: c_int::from((*y).ratio == 1),
                    },
                );
            }
            if (bounded != 0 || replaying != 0) && groups != 0 {
                let r = (*y).ratio as u32;
                let keep = replay_keep / r * r;
                if keep > g0 {
                    let skip = (keep - g0) / r;
                    groups = groups.saturating_sub(skip);
                    g0 = keep;
                }
            }
            if groups != 0 {
                let gc = Groups {
                    ratio: (*y).ratio as u32,
                    start: g0,
                    row0: g0.wrapping_sub(p32).wrapping_add(2),
                    packed: u32::from(packed_opt),
                    slice_off: (*y).comp_off as u64,
                    page_shift: (*y).kv_page_shift,
                    pad: 0,
                };
                ops::gpu_select_kernel(c, K_compress);
                ops::gpu_bind_buffer(c, 0, &raw const CK, 0);
                ops::gpu_bind_buffer(c, 1, &raw const CS, 0);
                ops::gpu_bind_buffer(c, 2, &raw const (*y).c_norm, 0);
                ops::gpu_bind_buffer(c, 3, cs, 0);
                ops::gpu_bind_buffer(c, 4, &raw const LAT, 0);
                ops::gpu_bind_buffer(c, 5, kv_addrs, 0);
                ops::gpu_copy_bytes(c, 6, (&raw const gc).cast::<c_void>(), size_of::<Groups>());
                ops::gpu_run_kernel(c, [groups, 1, 1], [512, 1, 1]);

                linear(
                    c,
                    LinearArgs {
                        w: &raw const (*y).i_wk,
                        m: groups as c_int,
                        input: &raw const LAT,
                        in_off: 0,
                        lda: HEAD_DIM as u32,
                        out: &raw const IK,
                        out_off: 0,
                        ldy: IDX_DIM as u32,
                        round: 1,
                    },
                );
                let mut gk_params = gc;
                gk_params.slice_off = (*y).key_off as u64;
                ops::gpu_select_kernel(c, K_index_key);
                ops::gpu_bind_buffer(c, 0, &raw const IK, 0);
                ops::gpu_bind_buffer(c, 1, &raw const (*y).i_knorm, 0);
                ops::gpu_bind_buffer(c, 2, cs, 0);
                ops::gpu_bind_buffer(c, 3, kv_addrs, 0);
                ops::gpu_copy_bytes(
                    c,
                    4,
                    (&raw const gk_params).cast::<c_void>(),
                    size_of::<Groups>(),
                );
                ops::gpu_run_kernel(c, [groups, 1, 1], [128, 1, 1]);
            }
        }

        let sel_off = (srow as usize) * ((IDX_TOPK + 1) as usize) * F32_BYTES;
        if (*y).index_source != 0 && visible > 0 {
            let cand = (*y).ratio == 1 && visible > CAND_TOP * CAND_BLOCK_TOKENS;
            let mut t0 = 0;
            while t0 < m {
                let rows = (m - t0).min(sc_rows) as u32;
                let seen = ((pos + t0 + rows as c_int) / (*y).ratio) as u32;
                let ix = IndexParams {
                    pos: p32 + t0 as u32,
                    ratio: (*y).ratio as u32,
                    stride: opt.ctx as u32,
                    cand: if cand && l > CAND_LAYER {
                        cand_words as u32
                    } else {
                        0
                    },
                    packed: u32::from(packed_opt),
                    page_shift: (*src).kv_page_shift,
                    slice_off: (*src).key_off as u64,
                };
                let cand_off = ((srow + t0) as usize) * (cand_words as usize) * F32_BYTES;
                ops::gpu_select_kernel(c, K_index_score);
                ops::gpu_bind_buffer(
                    c,
                    0,
                    &raw const QI,
                    ((r0 + t0) as usize) * (IDX_HEADS as usize) * (IDX_DIM as usize) * F32_BYTES,
                );
                ops::gpu_bind_buffer(
                    c,
                    1,
                    &raw const IW,
                    ((r0 + t0) as usize) * (IDX_HEADS as usize) * F32_BYTES,
                );
                ops::gpu_bind_buffer(c, 2, kv_addrs, 0);
                ops::gpu_bind_buffer(c, 3, cs, 0);
                ops::gpu_bind_buffer(c, 4, &raw const SC, 0);
                ops::gpu_copy_bytes(
                    c,
                    5,
                    (&raw const ix).cast::<c_void>(),
                    size_of::<IndexParams>(),
                );
                ops::gpu_bind_buffer(c, 6, &raw const CAND, cand_off);
                ops::gpu_run_kernel(c, [seen.div_ceil(256), rows, 1], [256, 1, 1]);

                let emit_cand = cand && l == CAND_LAYER;
                ops::parallel_group_if(c, emit_cand, |pc| {
                    if emit_cand {
                        let mut cx = ix;
                        cx.cand = cand_words as u32;
                        ops::gpu_select_kernel(pc, K_cand_topk);
                        ops::gpu_bind_buffer(pc, 0, &raw const SC, 0);
                        ops::gpu_bind_buffer(pc, 1, &raw const CAND, cand_off);
                        ops::gpu_copy_bytes(
                            pc,
                            2,
                            (&raw const cx).cast::<c_void>(),
                            size_of::<IndexParams>(),
                        );
                        ops::gpu_run_kernel(pc, [rows, 1, 1], [1024, 1, 1]);
                    }
                    ops::gpu_select_kernel(pc, K_index_topk);
                    ops::gpu_bind_buffer(pc, 0, &raw const SC, 0);
                    ops::gpu_bind_buffer(
                        pc,
                        1,
                        &raw const SEL,
                        sel_off + (t0 as usize) * ((IDX_TOPK + 1) as usize) * F32_BYTES,
                    );
                    ops::gpu_copy_bytes(
                        pc,
                        2,
                        (&raw const ix).cast::<c_void>(),
                        size_of::<IndexParams>(),
                    );
                    ops::gpu_bind_buffer(pc, 3, &raw const CAND, cand_off);
                    ops::gpu_run_kernel(pc, [rows, 1, 1], [1024, 1, 1]);
                });
                t0 += sc_rows;
            }
        }

        let comp_off = if (*y).ratio != 0 {
            (*src).comp_off as u64
        } else {
            0
        };
        let comp_shift = if (*y).ratio != 0 {
            (*src).kv_page_shift
        } else {
            0
        };
        let comp_buf = if (*y).ratio != 0 { kv_addrs } else { win };
        let has_comp = u32::from(visible > 0);
        if small_rows(m) {
            if m == 1 {
                let ar = Att {
                    win: Win {
                        pos: p32,
                        base,
                        modulus,
                    },
                    first: window_lower(l, p32),
                    comp_rows: has_comp,
                    packed,
                    slice_off: comp_off,
                    page_shift: comp_shift,
                    pad: 0,
                };
                attend_one(
                    c,
                    AttendOneArgs {
                        q: &raw const Q,
                        q_off: q,
                        ring: win,
                        comp: comp_buf,
                        sel: &raw const SEL,
                        sel_off,
                        sink: &raw const (*y).sink,
                        cs,
                        cs_off: 0,
                        o: &raw const O,
                        o_off: q,
                        at: &raw const ar,
                    },
                );
            } else {
                let tgt = ATGT
                    .ptr
                    .cast::<AttTarget>()
                    .add((l as usize) * (FEW as usize));
                for r in 0..m as usize {
                    let pos_r = p32 + r as u32;
                    let ar = Att {
                        win: Win {
                            pos: pos_r,
                            base,
                            modulus,
                        },
                        first: window_lower(l, pos_r),
                        comp_rows: has_comp,
                        packed,
                        slice_off: comp_off,
                        page_shift: comp_shift,
                        pad: 0,
                    };
                    let qr = q + r * (HEADS as usize) * (HEAD_DIM as usize) * F32_BYTES;
                    let sr = sel_off + r * ((IDX_TOPK + 1) as usize) * F32_BYTES;
                    *tgt.add(r) = AttTarget {
                        q: Q.address + qr as u64,
                        ring: (*win).address,
                        comp: (*comp_buf).address,
                        sel: SEL.address + sr as u64,
                        cs: (*cs).address,
                        o: O.address + qr as u64,
                        at: ar,
                    };
                }
                attend_batch(c, l, m, &raw const (*y).sink);
            }
        } else {
            let mut r = 0;
            while r < m {
                let mut rows = (m - r).min(QB_ROWS) as u32;
                let p = p32 + r as u32;
                let qr = q + (r as usize) * (HEADS as usize) * (HEAD_DIM as usize) * F32_BYTES;
                if ced_active != 0
                    && l >= ENCODER_LAST_LAYER
                    && p < ced_first
                    && p + rows > ced_first
                {
                    rows = ced_first - p;
                }
                let ar = Att {
                    win: Win {
                        pos: p,
                        base,
                        modulus,
                    },
                    first: window_lower(l, p),
                    comp_rows: has_comp,
                    packed,
                    slice_off: comp_off,
                    page_shift: comp_shift,
                    pad: 0,
                };
                ops::gpu_select_kernel(c, K_q_rope);
                ops::gpu_bind_buffer(c, 0, &raw const Q, qr);
                ops::gpu_bind_buffer(c, 1, cs, 0);
                ops::gpu_bind_buffer(c, 2, &raw const XB, 0);
                ops::gpu_copy_bytes(c, 3, (&raw const p).cast::<c_void>(), size_of::<u32>());
                ops::gpu_run_kernel(
                    c,
                    [((HEADS * HEAD_DIM) as u32) / VEC_ELEMS_PER_TG, rows, 1],
                    [256, 1, 1],
                );
                ops::gpu_select_kernel(c, K_attend_m);
                ops::gpu_bind_buffer(c, 0, &raw const XB, 0);
                ops::gpu_bind_buffer(c, 1, win, 0);
                ops::gpu_bind_buffer(c, 2, comp_buf, 0);
                ops::gpu_bind_buffer(
                    c,
                    3,
                    &raw const SEL,
                    sel_off + (r as usize) * ((IDX_TOPK + 1) as usize) * F32_BYTES,
                );
                ops::gpu_bind_buffer(c, 4, &raw const (*y).sink, 0);
                ops::gpu_bind_buffer(c, 5, &raw const O, qr);
                ops::gpu_copy_bytes(c, 6, (&raw const ar).cast::<c_void>(), size_of::<Att>());
                ops::gpu_run_kernel(c, [(HEADS as u32) / 32, rows, 1], [256, 1, 1]);
                r += rows as c_int;
            }
        }

        ops::parallel_group_if(c, m > 1, |pc| {
            if m > 1 {
                let keep = m.min(ring_cap) as u32;
                copy_rows(
                    pc,
                    &raw const WIN,
                    0,
                    &raw const (*y).ring,
                    0,
                    CopyParams {
                        first: p32 + m_u32 - keep,
                        count: keep,
                        src_base: base,
                        src_mod: modulus,
                        dst_base: 0,
                        dst_mod: ring_cap as u32,
                    },
                    K_copy_keys,
                );
            }
            ops::gpu_select_kernel(pc, K_attn_out);
            ops::gpu_bind_buffer(pc, 0, &raw const O, q);
            ops::gpu_bind_buffer(pc, 1, cs, 0);
            ops::gpu_bind_buffer(pc, 2, &raw const O, q);
            ops::gpu_copy_bytes(pc, 3, (&raw const p32).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel(
                pc,
                [((m * HEADS * HEAD_DIM) as u32) / VEC_ELEMS_PER_TG, 1, 1],
                [256, 1, 1],
            );
        });
    }
}

/// Runs batched attention across `m` distinct sequences during `deepseek_decode_rows`.
unsafe fn attend_multi_states(c: *mut GpuCommandBuffer, l: c_int, m: c_int, srow: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let y = layer_ptr(l);
        let src = layer_ptr((*y).src);
        let ring_cap = ring_rows() as u32;
        let pending_cap = pending_rows();
        let packed_opt = ds_opt().packed_state_rows != 0;
        let packed = u32::from((*y).ratio != 0 && packed_opt);
        let cs = if (*y).ratio != 0 {
            &raw const cs_comp
        } else {
            &raw const cs_base
        };
        let kwt = KWTGT
            .ptr
            .cast::<KvWinTarget>()
            .add((l as usize) * (FEW as usize));
        let mut positions = [0u32; FEW as usize];
        let states_ptr = (&raw const row_state).cast::<*mut State>();
        let pos_ptr = (&raw const row_pos).cast::<c_int>();
        for (r, pos_slot) in positions.iter_mut().enumerate().take(m as usize) {
            let p = *pos_ptr.add(r) as u32;
            *pos_slot = p;
            let st = *states_ptr.add(r);
            *kwt.add(r) = KvWinTarget {
                ring: (*st).ring[l as usize].address,
                win: Win {
                    pos: p,
                    base: 0,
                    modulus: ring_cap,
                },
                pad: 0,
            };
        }
        ops::gpu_select_kernel(c, K_kv_window_batch);
        ops::gpu_bind_buffer(c, 0, &raw const KV, 0);
        ops::gpu_bind_buffer(c, 1, &raw const (*y).kv_norm, 0);
        ops::gpu_bind_buffer(c, 2, cs, 0);
        ops::gpu_bind_buffer(
            c,
            3,
            &raw const KWTGT,
            (l as usize) * (FEW as usize) * size_of::<KvWinTarget>(),
        );
        ops::gpu_run_kernel(c, [m as u32, 1, 1], [512, 1, 1]);

        if (*y).kv_source != 0 {
            let row2 = 2 * (HEAD_DIM as usize) * F32_BYTES;
            let half = (pending_cap as usize) * (HEAD_DIM as usize) * F32_BYTES;
            if (*y).ratio == 2 {
                let comp_prods = [
                    Prod {
                        w: &raw const (*y).c_wkv,
                        out: &raw const CK,
                        off: row2,
                        ldy: HEAD_DIM as u32,
                    },
                    Prod {
                        w: &raw const (*y).c_wgate,
                        out: &raw const CS,
                        off: row2,
                        ldy: HEAD_DIM as u32,
                    },
                ];
                products(c, &comp_prods, m, &raw const X, 0, DIM as u32, 0);
            } else {
                linear(
                    c,
                    LinearArgs {
                        w: &raw const (*y).c_wkv,
                        m,
                        input: &raw const X,
                        in_off: 0,
                        lda: DIM as u32,
                        out: &raw const CK,
                        out_off: row2,
                        ldy: HEAD_DIM as u32,
                        round: 1,
                    },
                );
            }
            let mut comp_rows = [0usize; FEW as usize];
            let mut comp_g0 = [0u32; FEW as usize];
            let mut ncomp = 0usize;
            for (r, &p) in positions.iter().enumerate().take(m as usize) {
                let st = *states_ptr.add(r);
                let cstate = &raw const (*st).cstate[l as usize];
                let kv_addrs = &raw const (*st).kv.gpu_addrs;
                if (*y).ratio == 2 {
                    let src_off = (2 + r) * (HEAD_DIM as usize) * F32_BYTES;
                    let save = CopyParams {
                        first: p,
                        count: 1,
                        src_base: p,
                        src_mod: 1,
                        dst_base: 0,
                        dst_mod: pending_cap as u32,
                    };
                    copy_rows(c, &raw const CK, src_off, cstate, 0, save, K_copy_rows);
                    copy_rows(c, &raw const CS, src_off, cstate, half, save, K_copy_rows);
                    if (p & 1) == 0 {
                        continue;
                    }
                    let prev = CopyParams {
                        first: p - 1,
                        count: 1,
                        src_base: 0,
                        src_mod: pending_cap as u32,
                        dst_base: p - 1,
                        dst_mod: 1,
                    };
                    copy_rows(c, cstate, 0, &raw const CK, 0, prev, K_copy_rows);
                    copy_rows(c, cstate, half, &raw const CS, 0, prev, K_copy_rows);
                    let curr = CopyParams {
                        first: 0,
                        count: 1,
                        src_base: 0,
                        src_mod: 1,
                        dst_base: 0,
                        dst_mod: 1,
                    };
                    let row1 = (HEAD_DIM as usize) * F32_BYTES;
                    copy_rows(
                        c,
                        &raw const CK,
                        src_off,
                        &raw const CK,
                        row1,
                        curr,
                        K_copy_rows,
                    );
                    copy_rows(
                        c,
                        &raw const CS,
                        src_off,
                        &raw const CS,
                        row1,
                        curr,
                        K_copy_rows,
                    );
                    let gc = Groups {
                        ratio: 2,
                        start: p - 1,
                        row0: 0,
                        packed: u32::from(packed_opt),
                        slice_off: (*y).comp_off as u64,
                        page_shift: (*y).kv_page_shift,
                        pad: 0,
                    };
                    ops::gpu_select_kernel(c, K_compress);
                    ops::gpu_bind_buffer(c, 0, &raw const CK, 0);
                    ops::gpu_bind_buffer(c, 1, &raw const CS, 0);
                    ops::gpu_bind_buffer(c, 2, &raw const (*y).c_norm, 0);
                    ops::gpu_bind_buffer(c, 3, cs, 0);
                    ops::gpu_bind_buffer(
                        c,
                        4,
                        &raw const LAT,
                        ncomp * (HEAD_DIM as usize) * F32_BYTES,
                    );
                    ops::gpu_bind_buffer(c, 5, kv_addrs, 0);
                    ops::gpu_copy_bytes(
                        c,
                        6,
                        (&raw const gc).cast::<c_void>(),
                        size_of::<Groups>(),
                    );
                    ops::gpu_run_kernel(c, [1, 1, 1], [512, 1, 1]);
                    comp_rows[ncomp] = r;
                    comp_g0[ncomp] = p - 1;
                    ncomp += 1;
                } else {
                    let gc = Groups {
                        ratio: 1,
                        start: p,
                        row0: (2 + r) as u32,
                        packed: u32::from(packed_opt),
                        slice_off: (*y).comp_off as u64,
                        page_shift: (*y).kv_page_shift,
                        pad: 0,
                    };
                    ops::gpu_select_kernel(c, K_compress);
                    ops::gpu_bind_buffer(c, 0, &raw const CK, 0);
                    ops::gpu_bind_buffer(c, 1, &raw const CS, 0);
                    ops::gpu_bind_buffer(c, 2, &raw const (*y).c_norm, 0);
                    ops::gpu_bind_buffer(c, 3, cs, 0);
                    ops::gpu_bind_buffer(
                        c,
                        4,
                        &raw const LAT,
                        ncomp * (HEAD_DIM as usize) * F32_BYTES,
                    );
                    ops::gpu_bind_buffer(c, 5, kv_addrs, 0);
                    ops::gpu_copy_bytes(
                        c,
                        6,
                        (&raw const gc).cast::<c_void>(),
                        size_of::<Groups>(),
                    );
                    ops::gpu_run_kernel(c, [1, 1, 1], [512, 1, 1]);
                    comp_rows[ncomp] = r;
                    comp_g0[ncomp] = p;
                    ncomp += 1;
                }
            }
            if ncomp > 0 {
                linear(
                    c,
                    LinearArgs {
                        w: &raw const (*y).i_wk,
                        m: ncomp as c_int,
                        input: &raw const LAT,
                        in_off: 0,
                        lda: HEAD_DIM as u32,
                        out: &raw const IK,
                        out_off: 0,
                        ldy: IDX_DIM as u32,
                        round: 1,
                    },
                );
                for k in 0..ncomp {
                    let r = comp_rows[k];
                    let st = *states_ptr.add(r);
                    let gk_params = Groups {
                        ratio: (*y).ratio as u32,
                        start: comp_g0[k],
                        row0: 0,
                        packed: u32::from(packed_opt),
                        slice_off: (*y).key_off as u64,
                        page_shift: (*y).kv_page_shift,
                        pad: 0,
                    };
                    ops::gpu_select_kernel(c, K_index_key);
                    ops::gpu_bind_buffer(c, 0, &raw const IK, k * (IDX_DIM as usize) * F32_BYTES);
                    ops::gpu_bind_buffer(c, 1, &raw const (*y).i_knorm, 0);
                    ops::gpu_bind_buffer(c, 2, cs, 0);
                    ops::gpu_bind_buffer(c, 3, &raw const (*st).kv.gpu_addrs, 0);
                    ops::gpu_copy_bytes(
                        c,
                        4,
                        (&raw const gk_params).cast::<c_void>(),
                        size_of::<Groups>(),
                    );
                    ops::gpu_run_kernel(c, [1, 1, 1], [128, 1, 1]);
                }
            }
        }

        if (*y).index_source != 0 {
            for (r, &pos_r) in positions.iter().enumerate().take(m as usize) {
                let visible = if (*y).ratio != 0 {
                    (*pos_ptr.add(r) + 1) / (*y).ratio
                } else {
                    0
                };
                if visible <= 0 {
                    continue;
                }
                let cand = (*y).ratio == 1 && visible > CAND_TOP * CAND_BLOCK_TOKENS;
                let sel_off = ((srow as usize) + r) * ((IDX_TOPK + 1) as usize) * F32_BYTES;
                let cand_off = ((srow as usize) + r) * (cand_words as usize) * F32_BYTES;
                let st = *states_ptr.add(r);
                let kv_addrs = &raw const (*st).kv.gpu_addrs;
                let ix = IndexParams {
                    pos: pos_r,
                    ratio: (*y).ratio as u32,
                    stride: opt.ctx as u32,
                    cand: if cand && l > CAND_LAYER {
                        cand_words as u32
                    } else {
                        0
                    },
                    packed: u32::from(packed_opt),
                    page_shift: (*src).kv_page_shift,
                    slice_off: (*src).key_off as u64,
                };
                ops::gpu_select_kernel(c, K_index_score);
                ops::gpu_bind_buffer(
                    c,
                    0,
                    &raw const QI,
                    r * (IDX_HEADS as usize) * (IDX_DIM as usize) * F32_BYTES,
                );
                ops::gpu_bind_buffer(c, 1, &raw const IW, r * (IDX_HEADS as usize) * F32_BYTES);
                ops::gpu_bind_buffer(c, 2, kv_addrs, 0);
                ops::gpu_bind_buffer(c, 3, cs, 0);
                ops::gpu_bind_buffer(c, 4, &raw const SC, 0);
                ops::gpu_copy_bytes(
                    c,
                    5,
                    (&raw const ix).cast::<c_void>(),
                    size_of::<IndexParams>(),
                );
                ops::gpu_bind_buffer(c, 6, &raw const CAND, cand_off);
                ops::gpu_run_kernel(c, [(visible as u32).div_ceil(256), 1, 1], [256, 1, 1]);
                if cand && l == CAND_LAYER {
                    let mut cx = ix;
                    cx.cand = cand_words as u32;
                    ops::gpu_select_kernel(c, K_cand_topk);
                    ops::gpu_bind_buffer(c, 0, &raw const SC, 0);
                    ops::gpu_bind_buffer(c, 1, &raw const CAND, cand_off);
                    ops::gpu_copy_bytes(
                        c,
                        2,
                        (&raw const cx).cast::<c_void>(),
                        size_of::<IndexParams>(),
                    );
                    ops::gpu_run_kernel(c, [1, 1, 1], [1024, 1, 1]);
                }
                ops::gpu_select_kernel(c, K_index_topk);
                ops::gpu_bind_buffer(c, 0, &raw const SC, 0);
                ops::gpu_bind_buffer(c, 1, &raw const SEL, sel_off);
                ops::gpu_copy_bytes(
                    c,
                    2,
                    (&raw const ix).cast::<c_void>(),
                    size_of::<IndexParams>(),
                );
                ops::gpu_bind_buffer(c, 3, &raw const CAND, cand_off);
                ops::gpu_run_kernel(c, [1, 1, 1], [1024, 1, 1]);
            }
        }

        let comp_off = if (*y).ratio != 0 {
            (*src).comp_off as u64
        } else {
            0
        };
        let comp_shift = if (*y).ratio != 0 {
            (*src).kv_page_shift
        } else {
            0
        };
        let tgt = ATGT
            .ptr
            .cast::<AttTarget>()
            .add((l as usize) * (FEW as usize));
        for (r, &pos_r) in positions.iter().enumerate().take(m as usize) {
            let visible = if (*y).ratio != 0 {
                (*pos_ptr.add(r) + 1) / (*y).ratio
            } else {
                0
            };
            let st = *states_ptr.add(r);
            let ring = &raw const (*st).ring[l as usize];
            let comp = if (*y).ratio != 0 {
                &raw const (*st).kv.gpu_addrs
            } else {
                ring
            };
            let ar = Att {
                win: Win {
                    pos: pos_r,
                    base: 0,
                    modulus: ring_cap,
                },
                first: window_lower(l, pos_r),
                comp_rows: u32::from(visible > 0),
                packed,
                slice_off: comp_off,
                page_shift: comp_shift,
                pad: 0,
            };
            let qr = r * (HEADS as usize) * (HEAD_DIM as usize) * F32_BYTES;
            let sr = ((srow as usize) + r) * ((IDX_TOPK + 1) as usize) * F32_BYTES;
            *tgt.add(r) = AttTarget {
                q: Q.address + qr as u64,
                ring: (*ring).address,
                comp: (*comp).address,
                sel: SEL.address + sr as u64,
                cs: (*cs).address,
                o: O.address + qr as u64,
                at: ar,
            };
        }
        attend_batch(c, l, m, &raw const (*y).sink);
        ops::gpu_select_kernel(c, K_attn_out_batch);
        ops::gpu_bind_buffer(c, 0, &raw const O, 0);
        ops::gpu_bind_buffer(c, 1, cs, 0);
        ops::gpu_bind_buffer(c, 2, &raw const O, 0);
        ops::gpu_copy_bytes(
            c,
            3,
            positions.as_ptr().cast::<c_void>(),
            (m as usize) * size_of::<u32>(),
        );
        ops::gpu_run_kernel(
            c,
            [((HEADS * HEAD_DIM) as u32) / VEC_ELEMS_PER_TG, m as u32, 1],
            [256, 1, 1],
        );
    }
}

/// Multiplies `args.input` by a `DIM`-row matrix and expands outputs into four residual streams.
///
/// Uses the fused `mv_fp8_hc_post` / `mvm_fp8_hc_post` kernels for ungrouped FP8 matrices
/// when `small_rows(m)` holds and `m <= MV_HC_POST_MAX_M`.
pub(super) unsafe fn linear_hc_post(c: *mut GpuCommandBuffer, args: LinearHcPostArgs) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let w = args.w;
        if small_rows(args.m)
            && args.m <= MV_HC_POST_MAX_M
            && !(*w).s.obj.is_null()
            && (*w).group == 0
            && (*w).n == DIM
        {
            let q = Mvm {
                mv: mv_params(w, 1),
                m: args.m as u32,
                lda: args.lda,
                ldy: DIM as u32,
            };
            let tgs = (((*w).n as u32) * q.mv.split).div_ceil(MV_ROWS_PER_TG);
            ops::gpu_select_kernel(
                c,
                if args.m == 1 {
                    K_mv_fp8_hc_post
                } else {
                    K_mvm_fp8_hc_post
                },
            );
            ops::gpu_bind_buffer(c, 0, &raw const (*w).w, 0);
            ops::gpu_bind_buffer(c, 1, &raw const (*w).s, 0);
            ops::gpu_bind_buffer(c, 2, args.input, args.in_off);
            ops::gpu_bind_buffer(c, 3, args.mix, 0);
            ops::gpu_copy_bytes(
                c,
                4,
                (&raw const q).cast::<c_void>(),
                if args.m == 1 {
                    size_of::<Mv>()
                } else {
                    size_of::<Mvm>()
                },
            );
            ops::gpu_bind_buffer(c, 5, args.res, args.res_off);
            ops::gpu_bind_buffer(c, 6, args.out, 0);
            ops::gpu_run_kernel(c, [tgs, 1, 1], [256, 1, 1]);
            return;
        }
        linear(
            c,
            LinearArgs {
                w,
                m: args.m,
                input: args.input,
                in_off: args.in_off,
                lda: args.lda,
                out: &raw const AO,
                out_off: 0,
                ldy: DIM as u32,
                round: 1,
            },
        );
        ops::gpu_select_kernel(c, K_hc_post);
        ops::gpu_bind_buffer(c, 0, &raw const AO, 0);
        ops::gpu_bind_buffer(c, 1, args.mix, 0);
        ops::gpu_bind_buffer(c, 2, args.res, args.res_off);
        ops::gpu_bind_buffer(c, 3, args.out, 0);
        ops::gpu_run_kernel(
            c,
            [(DIM as u32) / VEC_ELEMS_PER_TG, args.m as u32, 1],
            [256, 1, 1],
        );
    }
}

/// Encodes the full attention sub-block of backbone layer `l` for batch `b`.
pub(super) unsafe fn attention(c: *mut GpuCommandBuffer, b: &Batch, l: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let y = layer_ptr(l);
        let m = b.m;
        let pred_res = need_residual_pred(m, l);
        hc_mix(
            c,
            HcMixArgs {
                m,
                h: &raw const HS,
                h_off: hs_off(b),
                y,
                ffn: false,
                mix: &raw const MA,
                mix_off: 0,
                pre: &raw const MF,
                pre_off: mf_off(b),
                xp: if pred_res { &raw const XP } else { ptr::null() },
            },
        );
        if pred_res {
            predict_residual(c, m, l);
            let _ = ops::gpu_signal(c, event);
        }
        let qkv_prods = [
            Prod {
                w: &raw const (*y).wq_a,
                out: &raw const QA,
                off: 0,
                ldy: QRANK as u32,
            },
            Prod {
                w: &raw const (*y).wkv,
                out: &raw const KV,
                off: 0,
                ldy: HEAD_DIM as u32,
            },
        ];
        products(c, &qkv_prods, m, &raw const XQ, 0, DIM as u32, 1);

        let n = QRANK as u32;
        let overlap_i_wproj = (*y).index_source != 0 && (*y).i_wproj.s.obj.is_null();
        ops::parallel_group_if(c, overlap_i_wproj, |pc| {
            ops::gpu_select_kernel(pc, K_rmsnorm);
            ops::gpu_bind_buffer(pc, 0, &raw const QA, 0);
            ops::gpu_bind_buffer(pc, 1, &raw const (*y).q_norm, 0);
            ops::gpu_bind_buffer(pc, 2, &raw const QR, 0);
            ops::gpu_bind_buffer(pc, 3, &raw const QRQ, 0);
            ops::gpu_copy_bytes(pc, 4, (&raw const n).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel(pc, [m as u32, 1, 1], [1024, 1, 1]);
            if overlap_i_wproj {
                linear(
                    pc,
                    LinearArgs {
                        w: &raw const (*y).i_wproj,
                        m,
                        input: &raw const X,
                        in_off: 0,
                        lda: DIM as u32,
                        out: &raw const IW,
                        out_off: 0,
                        ldy: IDX_HEADS as u32,
                        round: 1,
                    },
                );
            }
        });

        let qb_prods = [
            Prod {
                w: &raw const (*y).wq_b,
                out: &raw const Q,
                off: 0,
                ldy: (HEADS * HEAD_DIM) as u32,
            },
            Prod {
                w: &raw const (*y).i_wq_b,
                out: &raw const QI,
                off: 0,
                ldy: (IDX_HEADS * IDX_DIM) as u32,
            },
        ];
        let qb_count = if (*y).index_source != 0 { 2 } else { 1 };
        products(
            c,
            &qb_prods[..qb_count],
            m,
            &raw const QRQ,
            0,
            QRANK as u32,
            1,
        );
        if (*y).index_source != 0 && !overlap_i_wproj {
            linear(
                c,
                LinearArgs {
                    w: &raw const (*y).i_wproj,
                    m,
                    input: &raw const X,
                    in_off: 0,
                    lda: DIM as u32,
                    out: &raw const IW,
                    out_off: 0,
                    ldy: IDX_HEADS as u32,
                    round: 1,
                },
            );
        }
        if nrows > 1 {
            attend_multi_states(c, l, m, b.row);
        } else if nrows == 1 {
            let s0 = *(&raw const row_state).cast::<*mut State>();
            let p0 = *(&raw const row_pos).cast::<c_int>();
            if s0.cast_const() != bound {
                bind(s0);
            }
            attend_rows(c, l, 1, p0, 0, b.row);
            if !active.is_null() && active.cast_const() != bound {
                bind(active);
            }
        } else {
            attend_rows(c, l, m, b.pos, 0, b.row);
        }
        linear(
            c,
            LinearArgs {
                w: &raw const (*y).wo_a,
                m,
                input: &raw const O,
                in_off: 0,
                lda: (HEADS * HEAD_DIM) as u32,
                out: &raw const OA,
                out_off: 0,
                ldy: (OGROUPS * ORANK) as u32,
                round: 1,
            },
        );
        quant(
            c,
            &raw const OA,
            &raw const OA,
            (m as usize) * (OGROUPS as usize) * (ORANK as usize),
        );
        linear_hc_post(
            c,
            LinearHcPostArgs {
                w: &raw const (*y).wo_b,
                m,
                input: &raw const OA,
                in_off: 0,
                lda: (OGROUPS * ORANK) as u32,
                mix: &raw const MA,
                res: &raw const HS,
                res_off: hs_off(b),
                out: &raw const H1,
            },
        );
    }
}

/// Selects the top-k experts for up to three same-width router tables in one dispatch.
unsafe fn route_top(c: *mut GpuCommandBuffer, m: c_int, r: &[Routing], row: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let mut rp = [RouteParams::default(); MAX_PRODUCTS];
        ops::gpu_select_kernel(c, K_route);
        for (j, item) in r.iter().enumerate() {
            let y = item.y;
            rp[j] = RouteParams {
                k: item.k,
                stride: item.stride,
                n: (*y).gate.n as u32,
                weighted: item.weighted,
            };
            let j_i = j as c_int;
            ops::gpu_bind_buffer(c, 3 * j_i, item.lg, item.lg_off);
            ops::gpu_bind_buffer(c, 3 * j_i + 1, &raw const (*y).gate_bias, 0);
            ops::gpu_bind_buffer(c, 3 * j_i + 2, item.out, item.off);
            ops::gpu_bind_buffer(c, 10 + j_i, &raw const (*y).gate_bias_vl, 0);
        }
        ops::gpu_bind_buffer(c, 13, &raw const IMG, row as usize);
        ops::gpu_copy_bytes(
            c,
            9,
            rp.as_ptr().cast::<c_void>(),
            r.len() * size_of::<RouteParams>(),
        );
        ops::gpu_run_kernel(
            c,
            [m as u32, r.len() as u32, 1],
            [(*r[0].y).gate.n as u32, 1, 1],
        );
    }
}

/// Computes FFN hyper-connection mix, layer `l` routing, and next-layer lookahead predictions.
unsafe fn ffn_front(
    c: *mut GpuCommandBuffer,
    b: &Batch,
    l: c_int,
    prompt: Option<&PromptAhead>,
    skip: c_int,
) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let y = layer_ptr(l);
        let m = b.m;
        hc_mix(
            c,
            HcMixArgs {
                m,
                h: &raw const H1,
                h_off: skip as usize * (HC * DIM * STREAM_BYTES) as usize,
                y,
                ffn: true,
                mix: &raw const MF,
                mix_off: mf_off(b),
                pre: &raw const MA,
                pre_off: skip as usize * MIX as usize * F32_BYTES,
                xp: ptr::null(),
            },
        );
        let base_prod = Prod {
            w: &raw const (*y).gate,
            out: &raw const GL,
            off: 0,
            ldy: EXPERTS as u32,
        };
        let base_route = Routing {
            lg: &raw const GL,
            lg_off: 0,
            y,
            out: &raw const RT,
            off: 0,
            k: TOPK as u32,
            stride: RT_ROW_INTS as u32,
            weighted: 1,
        };
        let mut p = [base_prod; MAX_PRODUCTS];
        let mut r = [base_route; MAX_PRODUCTS];
        let mut n = 1usize;
        // Full-width predictions share the concurrent product and top-k dispatches.
        let joint = match prompt {
            Some(PromptAhead::Predict(k, regions)) if regions.contains(&(0..m)) => Some(*k),
            _ => None,
        };
        if let Some(ahead) = prompt
            && joint.is_none()
        {
            products(c, &p[..1], m, &raw const X, 0, DIM as u32, 0);
            route_top(c, m, &r[..1], b.row);
            if let PromptAhead::Predict(k, regions) = ahead {
                let target = layer_ptr(l + 1);
                for rows in regions.iter().filter(|r| !r.is_empty()) {
                    let count = rows.end - rows.start;
                    let offset = rows.start as usize * EXPERTS as usize * F32_BYTES;
                    linear(
                        c,
                        LinearArgs {
                            w: &raw const (*target).gate,
                            m: count,
                            input: &raw const X,
                            in_off: rows.start as usize * DIM as usize * F32_BYTES,
                            lda: DIM as u32,
                            out: &raw const GP,
                            out_off: offset,
                            ldy: EXPERTS as u32,
                            round: 0,
                        },
                    );
                    let prediction = Routing {
                        lg: &raw const GP,
                        lg_off: offset,
                        y: target,
                        out: &raw const PR,
                        off: rows.start as usize * PREDICT as usize * F32_BYTES,
                        k: *k as u32,
                        stride: PREDICT as u32,
                        weighted: 0,
                    };
                    route_top(c, count, &[prediction], b.row + rows.start);
                }
            }
            return;
        }
        let full = full_ahead(m);
        let max_ahead = if full { 2 } else { 1 };
        for a in 0..max_ahead {
            let target_layer = l + 1 + a;
            if target_layer >= LAYERS {
                break;
            }
            let fast = *(&raw const step_layer_fast)
                .cast::<u8>()
                .add(target_layer as usize);
            if prompt_pass == 0 && opt.routes_fd < 0 && fast != 0 {
                continue;
            }
            let k = if let Some(width) = joint {
                width as u32
            } else if !full || opt.routes_fd >= 0 {
                PREDICT as u32
            } else if a != 0 {
                AHEAD as u32
            } else {
                KEEP as u32
            };
            let target = layer_ptr(target_layer);
            let off = (a as usize) * (m as usize) * (EXPERTS as usize) * F32_BYTES;
            p[n] = Prod {
                w: &raw const (*target).gate,
                out: &raw const GP,
                off,
                ldy: EXPERTS as u32,
            };
            r[n] = Routing {
                lg: &raw const GP,
                lg_off: off,
                y: target,
                out: &raw const PR,
                off: (a as usize) * (m as usize) * (PREDICT as usize) * F32_BYTES,
                k,
                stride: PREDICT as u32,
                weighted: 0,
            };
            n += 1;
        }
        products(c, &p[..n], m, &raw const X, 0, DIM as u32, 0);
        route_top(c, m, &r[..n], b.row);
    }
}

/// Gets the scale address of a selected expert after its layer is expanded.
#[inline]
unsafe fn scale_address(layer: c_int, expert: c_int, raw: u64) -> u64 {
    use super::scales::{SCALE_LAYER, SCALE_STAGE, packed};
    use super::types::EXPERT_S;
    // SAFETY: The engine owns the fixed buffers. IDs come from the router or the layer table.
    unsafe {
        if !packed() {
            return raw;
        }
        let e = expert as u64;
        if layer < LAYERS {
            SCALE_LAYER.address + e * u64::from(EXPERT_S)
        } else {
            let i = (layer - LAYERS) as u64 * DRAFT_EXPERTS as u64 + e;
            SCALE_STAGE.address + i * u64::from(EXPERT_S)
        }
    }
}

/// Restores scales after the routing signal while host reads are in flight.
pub(super) unsafe fn expand_scales(c: *mut GpuCommandBuffer, layer: c_int, m: c_int) {
    use super::scales::{K_SCALE_LAYER, SCALE_BANK, SCALE_LAYER, packed};
    // SAFETY: Commands share the ordered engine queue. Each selected expert writes once.
    unsafe {
        if !packed() {
            return;
        }
        let args = [layer as u32, m as u32];
        ops::gpu_select_kernel(c, K_SCALE_LAYER);
        ops::gpu_bind_buffer(c, 0, &raw const SCALE_BANK, 0);
        ops::gpu_bind_buffer(c, 1, &raw const SCALE_LAYER, 0);
        ops::gpu_bind_buffer(c, 2, &raw const RT, 0);
        ops::gpu_copy_bytes(c, 3, args.as_ptr().cast(), size_of::<[u32; 2]>());
        ops::gpu_run_kernel(
            c,
            [
                super::scales::TILES_PER_EXPERT as u32,
                (m * TOPK).min(EXPERTS) as u32,
                1,
            ],
            [256, 1, 1],
        );
    }
}

/// Encodes the dense shared expert (`sh1`, `sh3`, SwiGLU, `sh2`) for `m` rows.
unsafe fn shared_expert(
    c: *mut GpuCommandBuffer,
    m: c_int,
    y: *const Layer,
    routed: Option<c_int>,
) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let up_prods = [
            Prod {
                w: &raw const (*y).sh1,
                out: &raw const SHG,
                off: 0,
                ldy: INTER as u32,
            },
            Prod {
                w: &raw const (*y).sh3,
                out: &raw const SHU,
                off: 0,
                ldy: INTER as u32,
            },
        ];
        let expand = routed.filter(|_| super::scales::packed());
        products(c, &up_prods, m, &raw const XQ, 0, DIM as u32, 1);
        ops::parallel_group_if(c, expand.is_some(), |c| {
            if let Some(layer) = expand {
                expand_scales(c, layer, m);
            }
            ops::gpu_select_kernel(c, K_swiglu);
            ops::gpu_bind_buffer(c, 0, &raw const SHG, 0);
            ops::gpu_bind_buffer(c, 1, &raw const SHU, 0);
            ops::gpu_bind_buffer(c, 2, &raw const SHH, 0);
            ops::gpu_run_kernel(
                c,
                [((m * INTER) as u32) / VEC_ELEMS_PER_TG, 1, 1],
                [256, 1, 1],
            );
        });
        linear(
            c,
            LinearArgs {
                w: &raw const (*y).sh2,
                m,
                input: &raw const SHH,
                in_off: 0,
                lda: INTER as u32,
                out: &raw const SHO,
                out_off: 0,
                ldy: DIM as u32,
                round: 1,
            },
        );
    }
}

/// Replaces uncached low-rank selections within `--substitute` key margin of a ready expert.
unsafe fn substitute(args: SubstituteArgs<'_>) -> c_int {
    // SAFETY: Caller supplies valid routing pointers covering `k` slots and `n` logits.
    unsafe {
        let k = args.k as usize;
        let n = args.n as usize;
        let is_read = |e: c_int| -> bool {
            args.read
                .is_some_and(|flags| flags[e as usize].load(Ordering::Relaxed) != 0)
        };
        let mut missing = false;
        for j in 0..k {
            let e = *args.idx.add(j);
            if expert_store_has_slot(experts_store, args.cl, e) == 0 && !is_read(e) {
                missing = true;
            }
        }
        if !missing {
            return 0;
        }
        let bias = if args.vl != 0 {
            (*args.y).gate_bias_vl.ptr
        } else {
            (*args.y).gate_bias.ptr
        }
        .cast::<f32>();
        let mut key = [0.0f32; EXPERTS as usize];
        let mut sc = [0.0f32; EXPERTS as usize];
        let mut keep = [false; SUB_KEEP_CAP];
        for e in 0..n {
            let s = router_score(*args.z.add(e));
            sc[e] = s;
            key[e] = s + *bias.add(e);
        }
        let keep_count = (SUB_KEEP as usize).min(k);
        for _ in 0..keep_count {
            let mut best: Option<usize> = None;
            for (j, &is_kept) in keep.iter().enumerate().take(k) {
                if is_kept {
                    continue;
                }
                let ej = *args.idx.add(j) as usize;
                if best.is_none_or(|b| sc[ej] > sc[*args.idx.add(b) as usize]) {
                    best = Some(j);
                }
            }
            if let Some(b) = best {
                keep[b] = true;
            }
        }
        let margin = ds_opt().substitute;
        let mut changed = 0;
        for j in (0..k).rev() {
            let cur = *args.idx.add(j);
            if keep[j] || expert_store_has_slot(experts_store, args.cl, cur) != 0 || is_read(cur) {
                continue;
            }
            let threshold = key[cur as usize] - margin;
            let mut best: c_int = -1;
            for e in 0..n {
                let ei = e as c_int;
                let mut taken = false;
                for i in 0..k {
                    if *args.idx.add(i) == ei {
                        taken = true;
                    }
                }
                if !taken
                    && key[e] >= threshold
                    && (best < 0 || key[e] > key[best as usize])
                    && ops::expert_store_is_ready(experts_store, args.cl, ei) != 0
                {
                    best = ei;
                }
            }
            if best >= 0 {
                *args.idx.add(j) = best;
                changed += 1;
            }
        }
        if changed == 0 {
            return 0;
        }
        let mut sum = 0.0f32;
        for j in 0..k {
            sum += sc[*args.idx.add(j) as usize];
        }
        for j in 0..k {
            *args.wts.add(j) =
                sc[*args.idx.add(j) as usize] / (sum + ROUTER_NORM_EPS) * ROUTER_WEIGHT_SCALE;
        }
        changed
    }
}

/// Parallel worker applying pass 0 (required read discovery) or pass 1 (substitution) to row `r`.
unsafe fn substitute_row(_ctx: *mut c_void, r: usize) {
    // SAFETY: Each worker owns distinct row index `r`; `SUB_READ` uses relaxed atomics.
    unsafe {
        let rt = RT.ptr.cast::<c_int>().add(r * RT_ROW_INTS);
        let rw = RT.ptr.cast::<f32>().add(r * RT_ROW_INTS + RT_WEIGHT_OFFSET);
        let z = GL.ptr.cast::<f32>().add(r * (EXPERTS as usize));
        let vl = c_int::from(*IMG.ptr.add((sub_row as usize) + r));
        let layer = sub_layer;
        if sub_pass != 0 {
            let replaced = substitute(SubstituteArgs {
                cl: layer,
                y: layer_ptr(layer),
                z,
                n: EXPERTS,
                idx: rt,
                wts: rw,
                k: TOPK,
                read: Some(&SUB_READ),
                vl,
            });
            *(&raw mut sub_count).cast::<c_int>().add(r) = replaced;
            return;
        }
        let mut idx = [0 as c_int; TOPK as usize];
        let mut w = [0.0f32; TOPK as usize];
        ptr::copy_nonoverlapping(rt, idx.as_mut_ptr(), TOPK as usize);
        ptr::copy_nonoverlapping(rw, w.as_mut_ptr(), TOPK as usize);
        let _ = substitute(SubstituteArgs {
            cl: layer,
            y: layer_ptr(layer),
            z,
            n: EXPERTS,
            idx: idx.as_mut_ptr(),
            wts: w.as_mut_ptr(),
            k: TOPK,
            read: None,
            vl,
        });
        for e in idx {
            if expert_store_has_slot(experts_store, layer, e) == 0 {
                SUB_READ[e as usize].store(1, Ordering::Relaxed);
            }
        }
    }
}

/// Substitutes uncached routed experts across all `m` rows of a prompt batch in two passes.
unsafe fn substitute_batch(l: c_int, m: c_int, row: c_int) {
    // SAFETY: Two barrier-synchronized parallel passes over disjoint rows `0..m`.
    unsafe {
        sub_layer = l;
        sub_row = row;
        for flag in &SUB_READ {
            flag.store(0, Ordering::Relaxed);
        }
        for pass in 0..2 {
            sub_pass = pass;
            ops::threads_apply(
                m as usize,
                ThreadsPriority::Initiated,
                ptr::null_mut(),
                substitute_row,
            );
        }
        let stats = expert_stats();
        let counts = (&raw const sub_count).cast::<c_int>();
        for r in 0..m as usize {
            (*stats).substituted += *counts.add(r) as u64;
        }
    }
}

/// Declares the indirect scale plane so Metal tracks the last reader before reuse.
unsafe fn read_scales(c: *mut GpuCommandBuffer, layer: c_int) {
    use super::scales::{SCALE_LAYER, SCALE_STAGE, packed};
    // SAFETY: The active pass retains its scale plane through completion of this command.
    unsafe {
        if packed() {
            ops::gpu_declare_read(
                c,
                if layer < LAYERS {
                    &raw const SCALE_LAYER
                } else {
                    &raw const SCALE_STAGE
                },
            );
        }
    }
}

/// Dispatches single-row `moe_up` and `moe_down` kernels for row `r` from `ETAB + eo`.
unsafe fn experts_go(
    c: *mut GpuCommandBuffer,
    l: c_int,
    r: c_int,
    eo: usize,
    mf: usize,
    hs: usize,
    pm: u32,
) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let g = gk_ptr(l);
        let gg = (*g).up != 0;
        let r_u = r as usize;
        read_scales(c, l);
        ops::gpu_select_kernel(c, if gg { (*g).up } else { K_moe_up });
        ops::gpu_bind_buffer(c, 0, &raw const ETAB, eo);
        ops::gpu_bind_buffer(c, 1, &raw const XQ, r_u * (DIM as usize) * F32_BYTES);
        ops::gpu_bind_buffer(
            c,
            2,
            &raw const MH,
            r_u * (TOPK as usize) * (INTER as usize) * F32_BYTES,
        );
        ops::gpu_run_kernel(c, [(INTER as u32) / 32, TOPK as u32, 1], [256, 1, 1]);

        let n = TOPK as u32;
        ops::gpu_select_kernel(c, if gg { (*g).down } else { K_moe_down });
        ops::gpu_bind_buffer(c, 0, &raw const ETAB, eo);
        ops::gpu_bind_buffer(
            c,
            1,
            &raw const MH,
            r_u * (TOPK as usize) * (INTER as usize) * F32_BYTES,
        );
        ops::gpu_bind_buffer(c, 2, &raw const SHO, r_u * (DIM as usize) * F32_BYTES);
        ops::gpu_bind_buffer(c, 3, &raw const MF, mf);
        ops::gpu_bind_buffer(
            c,
            4,
            &raw const H1,
            r_u * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize),
        );
        ops::gpu_bind_buffer(c, 5, &raw const HS, hs);
        ops::gpu_copy_bytes(c, 6, (&raw const n).cast::<c_void>(), size_of::<u32>());
        ops::gpu_copy_bytes(c, 7, (&raw const pm).cast::<c_void>(), size_of::<u32>());
        ops::gpu_bind_buffer(
            c,
            8,
            &raw const PARTS,
            r_u * (DIM as usize) * PARTS_ROW_SLOTS * F32_BYTES,
        );
        let down_div = if gg { 8 } else { 4 };
        let down_threads = 32 * (TOPK as u32) * if gg { 2 } else { 1 };
        ops::gpu_run_kernel(c, [(DIM as u32) / down_div, 1, 1], [down_threads, 1, 1]);
    }
}

/// Writes one row's `TOPK` [`ExpertRef`] descriptors sorted by expert ID into `ETAB + eo`.
unsafe fn fill_entries(
    c: *mut GpuCommandBuffer,
    l: c_int,
    eo: usize,
    experts: *const c_int,
    weights: *const f32,
    ready: Option<&[u8; EXPERTS as usize]>,
    want: u8,
) {
    // SAFETY: Caller supplies valid `TOPK`-element arrays and a mapped `ETAB` slice.
    unsafe {
        let mut idx = [0 as c_int; TOPK as usize];
        let mut wts = [0.0f32; TOPK as usize];
        ptr::copy_nonoverlapping(experts, idx.as_mut_ptr(), TOPK as usize);
        ptr::copy_nonoverlapping(weights, wts.as_mut_ptr(), TOPK as usize);
        for i in 1..TOPK as usize {
            let mut j = i;
            while j > 0 && idx[j - 1] > idx[j] {
                idx.swap(j, j - 1);
                wts.swap(j, j - 1);
                j -= 1;
            }
        }
        let dst = ETAB.ptr.add(eo).cast::<ExpertRef>();
        for k in 0..TOPK as usize {
            let mut at = [0u32; EXPERT_STORE_PARTS];
            let mut fresh = 0 as c_int;
            let include = ready.is_none_or(|r| r[idx[k] as usize] == want);
            let b = if include {
                ops::expert_store_get_buffer(
                    experts_store,
                    l,
                    idx[k],
                    at.as_mut_ptr(),
                    &raw mut fresh,
                )
            } else {
                ptr::null()
            };
            *dst.add(k) = if !b.is_null() {
                ExpertRef {
                    p: [
                        (*b).address + u64::from(at[0]),
                        scale_address(l, idx[k], (*b).address + u64::from(at[1])),
                        (*b).address + u64::from(at[2]),
                    ],
                    weight: wts[k],
                    pad: 0.0,
                }
            } else {
                ExpertRef {
                    p: [0, 0, 0],
                    weight: 0.0,
                    pad: 0.0,
                }
            };
            if !b.is_null() && fresh != 0 {
                ops::gpu_declare_read(c, b);
            }
        }
    }
}

/// Fills row `r`'s `ETAB` entries and dispatches its single-row MoE up/down kernels.
unsafe fn encode_experts(
    c: *mut GpuCommandBuffer,
    l: c_int,
    r: c_int,
    experts: *const c_int,
    weights: *const f32,
    mf: usize,
    hs: usize,
) {
    let eo = (l as usize) * ETAB_STRIDE + (r as usize) * ROW_ETAB_BYTES;
    // SAFETY: Caller ensures all selected experts are resident and held.
    unsafe {
        fill_entries(c, l, eo, experts, weights, None, 0);
        experts_go(c, l, r, eo, mf, hs, 0);
    }
}

/// Reduces split-wave single-row expert down-products in `PARTS` into residual streams `HS`.
unsafe fn experts_sum(c: *mut GpuCommandBuffer, r: c_int, mf: usize, hs: usize) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let n = TOPK as u32;
        let r_u = r as usize;
        ops::gpu_select_kernel(c, K_moe_parts);
        ops::gpu_bind_buffer(
            c,
            0,
            &raw const PARTS,
            r_u * (DIM as usize) * PARTS_ROW_SLOTS * F32_BYTES,
        );
        ops::gpu_bind_buffer(c, 1, &raw const SHO, r_u * (DIM as usize) * F32_BYTES);
        ops::gpu_bind_buffer(c, 2, &raw const MF, mf);
        ops::gpu_bind_buffer(
            c,
            3,
            &raw const H1,
            r_u * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize),
        );
        ops::gpu_bind_buffer(c, 4, &raw const HS, hs);
        ops::gpu_copy_bytes(c, 5, (&raw const n).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(c, [(DIM as u32) / VEC_ELEMS_PER_TG, 1, 1], [256, 1, 1]);
    }
}

/// Reduces `m` rows' expert down-products from `PARTS` in ascending expert-ID order.
unsafe fn experts_sum_m(
    c: *mut GpuCommandBuffer,
    m: c_int,
    mf: usize,
    hs: usize,
    topk: u32,
    mf_buf: *const Buf,
    hs_buf: *const Buf,
) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        ops::gpu_select_kernel(c, K_moe_parts_m);
        ops::gpu_bind_buffer(c, 0, &raw const PARTS, 0);
        ops::gpu_bind_buffer(c, 1, &raw const SHO, 0);
        ops::gpu_bind_buffer(c, 2, mf_buf, mf);
        ops::gpu_bind_buffer(c, 3, &raw const H1, 0);
        ops::gpu_bind_buffer(c, 4, hs_buf, hs);
        ops::gpu_copy_bytes(c, 5, (&raw const topk).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(
            c,
            [(DIM as u32) / VEC_ELEMS_PER_TG, m as u32, 1],
            [256, 1, 1],
        );
    }
}

/// Packs `m` rows' matching routed experts into [`ExpertGroup`] tiles of up to 4 pairs at `ETAB + eo`.
unsafe fn build_expert_groups(c: *mut GpuCommandBuffer, args: ExpertGroupArgs<'_>) -> c_int {
    // SAFETY: Caller ensures `m <= FEW`, `topk <= TOPK`, and selected experts are held.
    unsafe {
        let mut pair_key = [0u32; (FEW * TOPK) as usize];
        let mut pair_w = [0.0f32; (FEW * TOPK) as usize];
        let mut np = 0usize;
        let topk = args.topk as usize;
        for r in 0..args.m as usize {
            let mut idx = [0 as c_int; TOPK as usize];
            let mut wts = [0.0f32; TOPK as usize];
            for k in 0..topk {
                idx[k] = *args.rt.add(r * RT_ROW_INTS + k);
                wts[k] = *args.rw.add(r * RT_ROW_INTS + RT_WEIGHT_OFFSET + k);
            }
            for i in 1..topk {
                let mut j = i;
                while j > 0 && idx[j - 1] > idx[j] {
                    idx.swap(j, j - 1);
                    wts.swap(j, j - 1);
                    j -= 1;
                }
            }
            for k in 0..topk {
                if let Some(ready) = args.ready
                    && ready[idx[k] as usize] != args.want
                {
                    continue;
                }
                pair_key[np] = ((idx[k] as u32) << PAIR_KEY_EXPERT_SHIFT)
                    | ((r as u32) << PAIR_KEY_ROW_SHIFT)
                    | (k as u32);
                pair_w[np] = wts[k];
                np += 1;
            }
        }
        for i in 1..np {
            let key = pair_key[i];
            let w = pair_w[i];
            let mut j = i;
            while j > 0 && pair_key[j - 1] > key {
                pair_key[j] = pair_key[j - 1];
                pair_w[j] = pair_w[j - 1];
                j -= 1;
            }
            pair_key[j] = key;
            pair_w[j] = w;
        }
        let groups = ETAB.ptr.add(args.eo).cast::<ExpertGroup>();
        let mut ng = 0usize;
        let mut i = 0usize;
        while i < np {
            let e = (pair_key[i] >> PAIR_KEY_EXPERT_SHIFT) as c_int;
            let mut at = [0u32; EXPERT_STORE_PARTS];
            let mut fresh = 0 as c_int;
            let b = ops::expert_store_get_buffer(
                experts_store,
                args.l,
                e,
                at.as_mut_ptr(),
                &raw mut fresh,
            );
            if b.is_null() {
                die_msg(&format!("missing held expert {e} of layer {}", args.l));
            }
            if fresh != 0 {
                ops::gpu_declare_read(c, b);
            }
            let p = [
                (*b).address + u64::from(at[0]),
                scale_address(args.l, e, (*b).address + u64::from(at[1])),
                (*b).address + u64::from(at[2]),
            ];
            while i < np && (pair_key[i] >> PAIR_KEY_EXPERT_SHIFT) as c_int == e {
                let mut g = ExpertGroup {
                    p,
                    ..ExpertGroup::default()
                };
                let mut cnt = 0u32;
                while i < np
                    && (pair_key[i] >> PAIR_KEY_EXPERT_SHIFT) as c_int == e
                    && cnt < EXPERT_GROUP_CAP
                {
                    let key = pair_key[i];
                    let ci = cnt as usize;
                    g.row[ci] = ((key >> PAIR_KEY_ROW_SHIFT) & PAIR_KEY_ROW_MASK) as u16;
                    g.slot[ci] = (key & PAIR_KEY_SLOT_MASK) as u16;
                    g.weight[ci] = pair_w[i];
                    cnt += 1;
                    i += 1;
                }
                g.count = cnt;
                *groups.add(ng) = g;
                ng += 1;
            }
        }
        ng as c_int
    }
}

/// Evaluates grouped input projections after both matrices have arrived.
unsafe fn grouped_up(c: *mut GpuCommandBuffer, l: c_int, eo: usize, ng: c_int, topk: u32) {
    if ng <= 0 {
        return;
    }
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let gg = l < LAYERS && (*gk_ptr(l)).up_g != 0;
        let grid_y = ng as u32;
        read_scales(c, l);
        ops::gpu_select_kernel(c, if gg { (*gk_ptr(l)).up_g } else { K_moe_up_g });
        ops::gpu_bind_buffer(c, 0, &raw const ETAB, eo);
        ops::gpu_bind_buffer(c, 1, &raw const XQ, 0);
        ops::gpu_bind_buffer(c, 2, &raw const MH, 0);
        ops::gpu_copy_bytes(c, 3, (&raw const topk).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(c, [(INTER as u32) / 32, grid_y, 1], [256, 1, 1]);
    }
}

/// Finishes a grouped wave using its retained activations and complete weight buffers.
unsafe fn grouped_down(c: *mut GpuCommandBuffer, l: c_int, eo: usize, ng: c_int, topk: u32) {
    if ng <= 0 {
        return;
    }
    // SAFETY: The first projection and every outstanding transfer precede this dispatch.
    unsafe {
        let gg = l < LAYERS && (*gk_ptr(l)).up_g != 0;
        let grid_y = ng as u32;
        read_scales(c, l);
        ops::gpu_select_kernel(
            c,
            if gg {
                (*gk_ptr(l)).down_g
            } else {
                K_moe_down_g
            },
        );
        ops::gpu_bind_buffer(c, 0, &raw const ETAB, eo);
        ops::gpu_bind_buffer(c, 1, &raw const MH, 0);
        ops::gpu_bind_buffer(c, 2, &raw const PARTS, 0);
        ops::gpu_copy_bytes(c, 3, (&raw const topk).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(c, [(DIM as u32) / 32, grid_y, 1], [256, 1, 1]);
    }
}

/// Encodes both grouped projections in sequence when all inputs are ready.
unsafe fn experts_go_grouped(c: *mut GpuCommandBuffer, l: c_int, eo: usize, ng: c_int, topk: u32) {
    // SAFETY: Each tile names a held, complete expert.
    unsafe {
        grouped_up(c, l, eo, ng, topk);
        grouped_down(c, l, eo, ng, topk);
    }
}

/// Returns the `ETAB` byte offset for wave-2 late experts of row `r` in layer `l`.
#[inline(always)]
fn late_entries(l: c_int, r: c_int) -> usize {
    ((LAYERS + l) as usize) * ETAB_STRIDE + (r as usize) * ROW_ETAB_BYTES
}

/// Acquires one whole-layer hold on cache layer `l` if not already held by the active pass.
unsafe fn hold_layer_if_needed(l: c_int) {
    // SAFETY: Single engine thread owns per-pass `held_layers` bitmask (`CACHE_LAYERS < 64`).
    unsafe {
        let bit = 1u64 << (l as u32);
        if (held_layers & bit) == 0 {
            ops::expert_store_hold_layer(experts_store, l);
            held_layers |= bit;
        }
    }
}

/// Refreshes the GPU virtual-address table slice for reachable cache layer `l` when stale.
unsafe fn refresh_layer_addrs(l: c_int, generation: u64) {
    // SAFETY: Single engine thread maintains `layer_addr_gen` and `LAYER_ADDRS`.
    unsafe {
        let slot_gen = (&raw mut layer_addr_gen).cast::<u64>().add(l as usize);
        if *slot_gen == generation {
            return;
        }
        let count = if l < LAYERS { EXPERTS } else { DRAFT_EXPERTS };
        let dst = LAYER_ADDRS
            .ptr
            .cast::<LayerExpertAddr>()
            .add((l as usize) * (EXPERTS as usize));
        for e in 0..count {
            let mut at = [0u32; EXPERT_STORE_PARTS];
            let mut fresh = 0 as c_int;
            let b =
                ops::expert_store_get_buffer(experts_store, l, e, at.as_mut_ptr(), &raw mut fresh);
            if b.is_null() {
                die_msg(&format!(
                    "reachable DeepSeek layer {l} expert {e} has no slot"
                ));
            }
            *dst.add(e as usize) = LayerExpertAddr {
                p: [
                    (*b).address + u64::from(at[0]),
                    scale_address(l, e, (*b).address + u64::from(at[1])),
                    (*b).address + u64::from(at[2]),
                ],
                pad: 0,
            };
        }
        *slot_gen = generation;
    }
}

/// Requests and holds `experts[..n]` for layer `l`, returning how many reads were queued.
unsafe fn hold_experts(l: c_int, experts: *const c_int, n: c_int) -> c_int {
    // SAFETY: Single engine thread owns per-pass `held`.
    unsafe {
        if held.n != 0 {
            let held_layer = held.layer;
            die_msg(&format!("experts of layer {held_layer} are still held"));
        }
        let reading = ops::expert_store_hold(experts_store, l, experts, n);
        held.layer = l;
        held.n = n;
        let dst = (&raw mut held.experts).cast::<c_int>();
        ptr::copy_nonoverlapping(experts, dst, n as usize);
        reading
    }
}

/// Reads a completed GPU forecast and submits its candidates to the pass planner.
///
/// # Safety
/// The active pass owns the completed projection and the target layer's expert store.
unsafe fn plan_reads(
    planner: &mut ReadPlanner,
    layer: c_int,
    depth: usize,
    rows: c_int,
    out: &mut [c_int],
) -> usize {
    // SAFETY: Each signal covers all rows at this distance. The callbacks cannot yield.
    unsafe {
        let rows = rows as usize;
        let (ids, scores, start) = if depth == 0 {
            (PC.ptr, GPR.ptr, 0)
        } else {
            (PR.ptr, GP.ptr, (depth - 1) * rows)
        };
        let input = ForecastRows {
            layer: layer as usize,
            depth,
            ids: core::slice::from_raw_parts(
                ids.cast::<[c_int; PREDICT as usize]>().add(start),
                rows,
            ),
            logits: core::slice::from_raw_parts(
                scores.cast::<[f32; EXPERTS as usize]>().add(start),
                rows,
            ),
            bias: &*(*layer_ptr(layer))
                .gate_bias
                .ptr
                .cast::<[f32; EXPERTS as usize]>(),
        };
        let counts = decode_stats;
        planner.select(
            input,
            &counts,
            ops::transfer_benefit(experts_store),
            out,
            |expert| ops::expert_store_locate(experts_store, layer, expert),
            |expert, chance| ops::favor_predicted(experts_store, layer, expert, chance),
        )
    }
}

/// Orders unique predicted experts for `m` rows at `base_row` by descending frequency then rank.
unsafe fn rank_predictions(
    pr: *const c_int,
    m: c_int,
    base_row: c_int,
    width: usize,
    out: *mut c_int,
) -> c_int {
    // SAFETY: Caller supplies valid prediction matrix `pr` and `m * AHEAD` space in `out`.
    unsafe {
        if m == 1 {
            for k in 0..width {
                *out.add(k) = *pr.add((base_row as usize) * (PREDICT as usize) + k);
            }
            return width as c_int;
        }
        let mut freq = [0u8; EXPERTS as usize];
        let mut best = [0u8; EXPERTS as usize];
        let mut n = 0usize;
        for k in 0..width {
            for r in 0..m as usize {
                let e = *pr.add(((base_row as usize) + r) * (PREDICT as usize) + k);
                let eu = e as usize;
                if freq[eu] == 0 {
                    best[eu] = k as u8;
                    *out.add(n) = e;
                    n += 1;
                }
                freq[eu] += 1;
            }
        }
        for i in 1..n {
            let e = *out.add(i);
            let eu = e as usize;
            let mut j = i;
            while j > 0 {
                let prev = *out.add(j - 1) as usize;
                if freq[prev] < freq[eu] || (freq[prev] == freq[eu] && best[prev] > best[eu]) {
                    *out.add(j) = prev as c_int;
                    j -= 1;
                } else {
                    break;
                }
            }
            *out.add(j) = e;
        }
        n as c_int
    }
}

/// Submits decode read-aheads for layers `l + 1` and `l + 2` from router lookahead table `pr`.
unsafe fn read_ahead(l: c_int, m: c_int, pr: *const c_int, mut planner: Option<&mut ReadPlanner>) {
    // SAFETY: Single engine thread updates read-ahead queues from `pr`.
    unsafe {
        let mut keep = [0 as c_int; (FEW * KEEP) as usize];
        let mut next = [0 as c_int; (FEW * KEEP) as usize];
        let mut after = [0 as c_int; (FEW * AHEAD) as usize];
        let mut nk = 0usize;
        for r in 0..m as usize {
            for k in 0..KEEP as usize {
                keep[nk] = *pr.add(r * (PREDICT as usize) + k);
                nk += 1;
            }
        }
        let inflight = INFLIGHT * m;
        let fast_ptr = (&raw const step_layer_fast).cast::<u8>();
        if l + 1 < LAYERS && *fast_ptr.add((l + 1) as usize) == 0 {
            let nnext = if let Some(plan) = planner.as_deref_mut() {
                let selected = plan_reads(plan, l + 1, 1, m, &mut next) as c_int;
                plan.keep(l as usize + 1, &mut keep[..nk]);
                selected
            } else {
                let width = prediction::prediction_width(l as usize + 1, 0);
                rank_predictions(pr, m, 0, width, next.as_mut_ptr())
            };
            ops::expert_store_cancel_read_aheads(experts_store, l + 1, keep.as_ptr(), nk as c_int);
            ops::expert_store_read_ahead(experts_store, l + 1, next.as_ptr(), nnext, inflight);
        }
        if l + 2 < LAYERS && *fast_ptr.add((l + 2) as usize) == 0 {
            let stats = decode_stats;
            let budget = distant_budget(m as usize, &stats);
            let nafter = if let Some(plan) = planner {
                plan_reads(plan, l + 2, 2, m, &mut after) as c_int
            } else {
                let width = prediction::prediction_width(l as usize + 2, 1);
                rank_predictions(pr, m, m, width, after.as_mut_ptr())
            }
            .min(budget as c_int);
            ops::expert_store_read_ahead(experts_store, l + 2, after.as_ptr(), nafter, inflight);
        }
    }
}

/// Refines layer `layer`'s read-aheads from pre-attention residual predictions.
unsafe fn read_residual_ahead(layer: c_int, keep: &[c_int], first: &[c_int], inflight: c_int) {
    // SAFETY: Caller supplies valid expert lists for `layer`.
    unsafe {
        ops::expert_store_cancel_read_aheads(
            experts_store,
            layer,
            keep.as_ptr(),
            keep.len() as c_int,
        );
        ops::expert_store_read_ahead(
            experts_store,
            layer,
            first.as_ptr(),
            first.len() as c_int,
            inflight,
        );
    }
}

/// Submits next-layer read-aheads for prompt or approximate-verify batches.
unsafe fn read_ahead_rows(m: c_int, l: c_int, pr: *const c_int, ahead: c_int, inflight: c_int) {
    if l + 1 >= LAYERS {
        return;
    }
    let mut want = [false; EXPERTS as usize];
    let mut list = [0 as c_int; EXPERTS as usize];
    let mut nl = 0usize;
    if ahead > PREDICT {
        want.fill(true);
    } else {
        // SAFETY: `pr` holds `m * PREDICT` valid expert IDs.
        unsafe {
            for r in 0..m as usize {
                // A prompt row can select at most TOPK experts.
                for k in 0..ahead.min(TOPK) as usize {
                    let e = *pr.add(r * (PREDICT as usize) + k) as usize;
                    want[e] = true;
                }
            }
        }
    }
    for (e, &flag) in want.iter().enumerate() {
        if flag {
            list[nl] = e as c_int;
            nl += 1;
        }
    }
    // SAFETY: `experts_store` is active and `list[..nl]` holds unique layer expert IDs.
    unsafe {
        ops::expert_store_read_ahead(experts_store, l + 1, list.as_ptr(), nl as c_int, inflight);
    }
}

/// Copies the latest decoded step's routed expert IDs and origin codes for `row` into `out`.
///
/// Returns `true` when `row` completed every backbone layer in the latest step, or `false` otherwise.
pub fn deepseek_read_routes(row: usize, mut out: crate::bytes::RouteRowMut<'_>) -> bool {
    // SAFETY: Reads static routing telemetry arrays on the engine thread after bounds validation.
    unsafe {
        if row >= FEW as usize || route_steps == 0 {
            return false;
        }
        let step_row = &*(&raw const route_step)
            .cast::<[u64; LAYERS as usize]>()
            .add(row);
        if step_row.iter().any(|&step| step != route_steps) {
            return false;
        }
        let ids = &*(&raw const route_id)
            .cast::<[[u16; TOPK as usize]; LAYERS as usize]>()
            .add(row);
        let from = &*(&raw const route_from)
            .cast::<[[u8; TOPK as usize]; LAYERS as usize]>()
            .add(row);
        out.copy_layers(ids, from)
    }
}

/// Selects up to `NEAR_MISSES` unselected expert indices with the highest logits in one row.
pub(super) fn top_near_misses(
    row_logits: &[f32],
    used: &[u8; EXPERTS as usize],
    out: &mut [usize; NEAR_MISSES as usize],
) -> usize {
    let cap = NEAR_MISSES as usize;
    let mut top_val = [0.0f32; NEAR_MISSES as usize];
    let mut nt = 0usize;
    for (e, (&val, &is_used)) in row_logits.iter().zip(used.iter()).enumerate() {
        if is_used == 0 && (nt < cap || val > top_val[nt - 1]) {
            let mut k = if nt < cap {
                let cur = nt;
                nt += 1;
                cur
            } else {
                nt - 1
            };
            while k > 0 && val > top_val[k - 1] {
                out[k] = out[k - 1];
                top_val[k] = top_val[k - 1];
                k -= 1;
            }
            out[k] = e;
            top_val[k] = val;
        }
    }
    nt
}

/// Gives cache credit in the same score order as the decode router.
///
/// # Safety
/// The active pass holds this layer's experts and all `m` router output rows are complete.
unsafe fn near_misses(
    l: c_int,
    m: c_int,
    used: &[u8; EXPERTS as usize],
    mut planner: Option<&mut ReadPlanner>,
) {
    // SAFETY: Decode selects text tokens. The gate bias covers every expert in this layer.
    unsafe {
        let experts = EXPERTS as usize;
        let bias =
            core::slice::from_raw_parts((*layer_ptr(l)).gate_bias.ptr.cast::<f32>(), experts);
        let gate_logits = core::slice::from_raw_parts(GL.ptr.cast::<f32>(), (m as usize) * experts);
        let mut list = [0 as c_int; EXPERTS as usize];
        let mut n = 0usize;
        let mut listed = [false; EXPERTS as usize];
        for row_logits in gate_logits.as_chunks::<{ EXPERTS as usize }>().0 {
            let mut scores = [0.0; EXPERTS as usize];
            for ((score, &value), &correction) in scores.iter_mut().zip(row_logits).zip(bias) {
                *score = router_score(value) + correction;
            }
            if let Some(p) = planner.take() {
                p.observe(l as usize, &scores);
            }
            let mut top = [0usize; NEAR_MISSES as usize];
            let nt = top_near_misses(&scores, used, &mut top);
            for &e in &top[..nt] {
                if !listed[e] {
                    listed[e] = true;
                    list[n] = e as c_int;
                    n += 1;
                }
            }
        }
        let counts = decode_stats;
        ops::finish_decode_layer(experts_store, l, &list[..n], used, &counts);
        if other_passes == 0 {
            prediction::with_reuse_credit(|credit| {
                ops::credit_neighbors(experts_store, credit, Some(l))
            });
        }
    }
}

/// Runs routed experts for `m <= FEW` rows, with early ready-layer commit and two-wave split.
///
/// When `args.may_split` is set, no demand reads were queued, `l < LAYERS - 1`, and all
/// selected experts are already ready, commits layer `l`'s experts before read-ahead
/// bookkeeping so the GPU stays busy. Otherwise leaves the final command buffer open in `*c`.
pub(super) unsafe fn routed_rows(
    c: *mut GpuCommandBuffer,
    b: &Batch,
    l: c_int,
    args: RoutedRowsArgs,
    mut planner: Option<&mut ReadPlanner>,
) {
    // SAFETY: Single engine thread manages routing buffers, expert holds, and command buffer `c`.
    unsafe {
        let m = b.m;
        let rt = RT.ptr.cast::<c_int>();
        let rw = RT.ptr.cast::<f32>();
        let mut need = [0 as c_int; EXPERTS as usize];
        let mut nn = 0usize;
        let mut nready = 0usize;
        let mut chosen = [0 as c_int; (FEW * TOPK) as usize];
        let mut used = [0u8; EXPERTS as usize];
        let mut ready = [0u8; EXPERTS as usize];
        let stats = expert_stats();
        if args.approx {
            for r in 0..m as usize {
                ptr::copy_nonoverlapping(
                    rt.add(r * RT_ROW_INTS),
                    chosen.as_mut_ptr().add(r * (TOPK as usize)),
                    TOPK as usize,
                );
                let replaced = substitute(SubstituteArgs {
                    cl: l,
                    y: layer_ptr(l),
                    z: GL.ptr.cast::<f32>().add(r * (EXPERTS as usize)),
                    n: EXPERTS,
                    idx: rt.add(r * RT_ROW_INTS),
                    wts: rw.add(r * RT_ROW_INTS + RT_WEIGHT_OFFSET),
                    k: TOPK,
                    read: None,
                    vl: c_int::from(*IMG.ptr.add((b.row as usize) + r)),
                });
                (*stats).substituted += replaced as u64;
            }
        }
        let record = prompt_pass == 0 && l < LAYERS;
        let mut extra = [0u32; FEW as usize];
        let rt_rows = core::slice::from_raw_parts(rt, (m as usize) * RT_ROW_INTS);
        for (r, rt_row) in rt_rows.as_chunks::<RT_ROW_INTS>().0.iter().enumerate() {
            let out_row = b.row + r as c_int;
            let row_chosen = &chosen[r * (TOPK as usize)..(r + 1) * (TOPK as usize)];
            for (k, (&e, &orig_e)) in rt_row[..TOPK as usize]
                .iter()
                .zip(row_chosen.iter())
                .enumerate()
            {
                let first = used[e as usize] == 0;
                // Earlier router picks have more votes. Count a shared expert once.
                used[e as usize] = used[e as usize].max((TOPK as usize - k) as u8);
                let where_idx = if args.approx && e != orig_e {
                    4usize
                } else {
                    match ops::expert_store_locate(experts_store, l, e) {
                        ExpertPlace::OnSsd => 0,
                        ExpertPlace::InMemory => 1,
                        ExpertPlace::ReadAhead => 2,
                        ExpertPlace::BeingReadAhead => 3,
                    }
                };
                if first && matches!(where_idx, 0 | 2 | 3) {
                    extra[r] += 1;
                }
                match where_idx {
                    0 => (*stats).row_ssd += 1,
                    1 => (*stats).row_own += 1,
                    2 => (*stats).row_ahead += 1,
                    3 => (*stats).row_late += 1,
                    _ => (*stats).row_sub += 1,
                }
                if record && out_row < FEW {
                    let id_slot = (&raw mut route_id)
                        .cast::<[[u16; TOPK as usize]; LAYERS as usize]>()
                        .add(out_row as usize)
                        .cast::<[u16; TOPK as usize]>()
                        .add(l as usize)
                        .cast::<u16>()
                        .add(k);
                    let from_slot = (&raw mut route_from)
                        .cast::<[[u8; TOPK as usize]; LAYERS as usize]>()
                        .add(out_row as usize)
                        .cast::<[u8; TOPK as usize]>()
                        .add(l as usize)
                        .cast::<u8>()
                        .add(k);
                    let step_slot = (&raw mut route_step)
                        .cast::<[u64; LAYERS as usize]>()
                        .add(out_row as usize)
                        .cast::<u64>()
                        .add(l as usize);
                    *id_slot = e as u16;
                    *from_slot = ((where_idx + ROUTE_FROM_SHIFT) % ROUTE_FROM_MOD) as u8;
                    *step_slot = route_steps;
                }
            }
        }
        for (e, &flag) in used.iter().enumerate() {
            if flag != 0 {
                need[nn] = e as c_int;
                nn += 1;
            }
        }
        if record && verifying != 0 && opt.draft != 0 {
            prediction::observe_verification(&extra[..m as usize]);
        }
        (*stats).row_unique += nn as u64;
        let t0 = monotonic_seconds();
        let reading = hold_experts(l, need.as_ptr(), nn as c_int);
        let mut early_done = false;
        let mut te = 0.0;
        if args.may_split && reading == 0 && l < LAYERS - 1 {
            let mut ready_all = true;
            for &e in &need[..nn] {
                if ops::expert_store_is_ready(experts_store, l, e) == 0 {
                    ready_all = false;
                    break;
                }
            }
            if ready_all {
                let ts_enc = monotonic_seconds();
                *c = ops::gpu_begin(gpu);
                if m == 1 {
                    encode_experts(c, l, 0, rt, rw.add(RT_WEIGHT_OFFSET), mf_off(b), hs_off(b));
                } else {
                    let eo = (l as usize) * ETAB_STRIDE;
                    let ng = build_expert_groups(
                        c,
                        ExpertGroupArgs {
                            l,
                            eo,
                            m,
                            topk: TOPK,
                            rt,
                            rw,
                            ready: None,
                            want: 0,
                        },
                    );
                    experts_go_grouped(c, l, eo, ng, TOPK as u32);
                    experts_sum_m(
                        c,
                        m,
                        mf_off(b),
                        hs_off(b),
                        TOPK as u32,
                        &raw const MF,
                        &raw const HS,
                    );
                }
                model_commit(c);
                te = monotonic_seconds() - ts_enc;
                early_done = true;
            }
        }
        ops::retire_unselected(experts_store, l, &need[..nn]);
        ops::expert_store_unprotect_read_aheads(experts_store, l);
        if prompt_pass == 0 && l < LAYERS {
            near_misses(l, m, &used, planner.as_deref_mut());
        }
        if reading != 0 {
            let counts = decode_stats;
            let progress = f64::from(ops::transfer_benefit(experts_store));
            let units = counts.misses as f64 + counts.prefetch_hits as f64 * (1.0 - progress);
            let estimate = if prompt_pass == 0 && units > 0.0 && counts.read_s > 0.0 {
                let remaining = ops::pending_work(experts_store, l, &need[..nn]);
                counts.read_s * remaining / units
            } else {
                f64::from(reading) * read_wait_per_read
            };
            keep_clock(estimate);
        }
        if full_ahead(m) {
            // Train only after demand reads for this layer are in flight.
            if let Some(plan) = planner.as_deref_mut() {
                plan.finish(l as usize, rt_rows);
            }
            read_ahead(l, m, PR.ptr.cast::<c_int>(), planner);
        } else {
            read_ahead_rows(m, l, PR.ptr.cast::<c_int>(), args.ahead, args.inflight);
        }
        let ph = (&raw mut phase_s).cast::<f64>();
        if early_done {
            let t1 = monotonic_seconds();
            let bookkeep = (t1 - t0) - te;
            *ph.add(3) += bookkeep;
            *ph.add(4) -= bookkeep;
            return;
        }
        for &e in &need[..nn] {
            let r = ops::expert_store_is_ready(experts_store, l, e) as u8;
            ready[e as usize] = r;
            nready += usize::from(r);
        }
        let split = args.may_split && nready > 0 && nready < nn;
        // Compact each native wave so late arrivals run only the missing experts.
        let grouped = m > 1 || (split && (*gk_ptr(l)).up == 0);
        if split {
            *c = ops::gpu_begin(gpu);
            let eo = (l as usize) * ETAB_STRIDE;
            if !grouped {
                fill_entries(c, l, eo, rt, rw.add(RT_WEIGHT_OFFSET), Some(&ready), 1);
                experts_go(c, l, 0, eo, mf_off(b), hs_off(b), 1);
            } else {
                let ng = build_expert_groups(
                    c,
                    ExpertGroupArgs {
                        l,
                        eo,
                        m,
                        topk: TOPK,
                        rt,
                        rw,
                        ready: Some(&ready),
                        want: 1,
                    },
                );
                experts_go_grouped(c, l, eo, ng, TOPK as u32);
            }
            model_commit(c);
        }
        let t1 = monotonic_seconds();
        // A late batch can run its input matrices before the remaining down-projection reads.
        let started = if split
            && grouped
            && other_passes == 0
            && super::scales::packed()
            && crate::engine::expert_store::wait_inputs(experts_store, l, &need[..nn])
        {
            let eo = late_entries(l, 0);
            *c = ops::gpu_begin(gpu);
            let ng = build_expert_groups(
                c,
                ExpertGroupArgs {
                    l,
                    eo,
                    m,
                    topk: TOPK,
                    rt,
                    rw,
                    ready: Some(&ready),
                    want: 0,
                },
            );
            grouped_up(c, l, eo, ng, TOPK as u32);
            model_commit(c);
            Some(ng)
        } else {
            None
        };
        ops::expert_store_wait_for_reads(experts_store, l, need.as_ptr(), nn as c_int);
        let t2 = monotonic_seconds();
        if reading != 0 {
            read_wait_per_read = (t2 - t1) / f64::from(reading);
        }
        *ph.add(3) += t1 - t0;
        *ph.add(2) += t2 - t1;
        *ph.add(4) -= t2 - t0;
        *c = ops::gpu_begin(gpu);
        if !grouped {
            let mf = mf_off(b);
            let hs = hs_off(b);
            if !split {
                encode_experts(c, l, 0, rt, rw.add(RT_WEIGHT_OFFSET), mf, hs);
            } else {
                let eo = late_entries(l, 0);
                fill_entries(c, l, eo, rt, rw.add(RT_WEIGHT_OFFSET), Some(&ready), 0);
                experts_go(c, l, 0, eo, mf, hs, 1);
                experts_sum(c, 0, mf, hs);
            }
        } else {
            let eo = if split {
                ((LAYERS + l) as usize) * ETAB_STRIDE
            } else {
                (l as usize) * ETAB_STRIDE
            };
            if let Some(ng) = started {
                grouped_down(c, l, eo, ng, TOPK as u32);
            } else {
                let ng = build_expert_groups(
                    c,
                    ExpertGroupArgs {
                        l,
                        eo,
                        m,
                        topk: TOPK,
                        rt,
                        rw,
                        ready: if split { Some(&ready) } else { None },
                        want: 0,
                    },
                );
                experts_go_grouped(c, l, eo, ng, TOPK as u32);
            }
            experts_sum_m(
                c,
                m,
                mf_off(b),
                hs_off(b),
                TOPK as u32,
                &raw const MF,
                &raw const HS,
            );
        }
    }
}

/// Runs routed experts for a prompt batch, overlapping ready experts with pending SSD reads.
unsafe fn routed_batch(
    c: *mut GpuCommandBuffer,
    b: &Batch,
    l: c_int,
    ahead: &PromptAhead,
    skip: c_int,
    wait_after_reads: *const PassWait,
    approx: bool,
) {
    // The current and next prompt layers can each need every expert.
    const PROMPT_INFLIGHT: c_int = 2 * EXPERTS;
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        debug_assert!(!small_rows(b.m));
        let m = b.m;
        // Another pass can release a larger allocation during a read wait.
        // Select by this batch's requirement so its own capacity always suffices.
        let (_, output_bytes, _) = super::state::shared_projection_bytes(m as usize);
        let gathered = if super::state::gathered_bytes(m as usize) <= output_bytes {
            &raw const O
        } else {
            &raw const XB
        };
        let mut count = [0 as c_int; EXPERTS as usize];
        let mut start = [0 as c_int; EXPERTS as usize];
        let mut need = [0 as c_int; EXPERTS as usize];
        let mut nn = 0usize;
        let mut nready = 0usize;
        let mut ready = [0u8; EXPERTS as usize];
        let rt = RT.ptr.cast::<c_int>();
        if approx {
            substitute_batch(l, m, b.row);
        }
        {
            let rt_slice = core::slice::from_raw_parts(rt, (m as usize) * RT_ROW_INTS);
            for rt_row in rt_slice.as_chunks::<RT_ROW_INTS>().0 {
                for &e in &rt_row[..TOPK as usize] {
                    count[e as usize] += 1;
                }
            }
        }
        let mut s = 0 as c_int;
        for (e, (st_slot, &c_val)) in start.iter_mut().zip(count.iter()).enumerate() {
            *st_slot = s;
            s += c_val;
            if c_val != 0 {
                need[nn] = e as c_int;
                nn += 1;
            }
        }
        let mut t0 = monotonic_seconds();
        let _ = hold_experts(l, need.as_ptr(), nn as c_int);
        credit_prompt_routes(experts_store, l, &count, m);
        // A later batch can still select an unused prediction for this layer.
        if b.row + m == prefill_n {
            ops::retire_unselected(experts_store, l, &need[..nn]);
        }
        ops::expert_store_unprotect_read_aheads(experts_store, l);
        match ahead {
            PromptAhead::None => {}
            PromptAhead::All => read_ahead_rows(m, l, PR.ptr.cast(), EXPERTS, PROMPT_INFLIGHT),
            PromptAhead::Predict(k, regions) => {
                for rows in regions.iter().filter(|r| !r.is_empty()) {
                    read_ahead_rows(
                        rows.end - rows.start,
                        l,
                        PR.ptr
                            .cast::<c_int>()
                            .add(rows.start as usize * PREDICT as usize),
                        *k,
                        PROMPT_INFLIGHT,
                    );
                }
            }
        }
        if !wait_after_reads.is_null() {
            // This pass owns its route tables. No GPU encoder or mutable
            // slices of the shared scratch buffers are live across the yield.
            let before = monotonic_seconds();
            pass_wait(wait_after_reads);
            t0 += monotonic_seconds() - before;
        }
        let total_pairs = (m as usize) * (TOPK as usize);
        let rt_slice =
            core::slice::from_raw_parts(RT.ptr.cast::<c_int>(), (m as usize) * RT_ROW_INTS);
        let rw_slice =
            core::slice::from_raw_parts(RT.ptr.cast::<f32>(), (m as usize) * RT_ROW_INTS);
        let ptok = core::slice::from_raw_parts_mut(PTOK.ptr.cast::<c_int>(), total_pairs);
        let tp = core::slice::from_raw_parts_mut(TP.ptr.cast::<c_int>(), total_pairs);
        let pw = core::slice::from_raw_parts_mut(PW.ptr.cast::<f32>(), total_pairs);
        let mut cursor = start;
        for (r, ((rt_row, rw_row), tp_row)) in rt_slice
            .as_chunks::<RT_ROW_INTS>()
            .0
            .iter()
            .zip(rw_slice.as_chunks::<RT_ROW_INTS>().0.iter())
            .zip(tp.as_chunks_mut::<{ TOPK as usize }>().0.iter_mut())
            .enumerate()
        {
            let mut ek = [0 as c_int; TOPK as usize];
            let mut qk = [0 as c_int; TOPK as usize];
            let ids = &rt_row[..TOPK as usize];
            let weights = &rw_row[RT_WEIGHT_OFFSET..RT_WEIGHT_OFFSET + (TOPK as usize)];
            for ((&e, &w), (ek_slot, qk_slot)) in ids
                .iter()
                .zip(weights.iter())
                .zip(ek.iter_mut().zip(qk.iter_mut()))
            {
                let eu = e as usize;
                let q = cursor[eu];
                cursor[eu] = q + 1;
                let qu = q as usize;
                ptok[qu] = r as c_int;
                pw[qu] = w;
                *ek_slot = e;
                *qk_slot = q;
            }
            for i in 1..TOPK as usize {
                let mut j = i;
                while j > 0 && ek[j - 1] > ek[j] {
                    ek.swap(j, j - 1);
                    qk.swap(j, j - 1);
                    j -= 1;
                }
            }
            tp_row.copy_from_slice(&qk);
        }
        for &e in &need[..nn] {
            let r = ops::expert_store_is_ready(experts_store, l, e) as u8;
            ready[e as usize] = r;
            nready += usize::from(r);
        }
        let split = other_passes == 0 && nready > 0 && nready < nn;
        let tiles = TILES.ptr.cast::<MoeTile>();
        let mut nt1 = 0usize;
        let g = gk_ptr(l);
        let gg = (*g).up != 0;
        let per = if gg { MOE_TILE_GGUF } else { MOE_TILE_MXFP4 };
        let np = (m as u32) * (TOPK as u32);
        if split {
            *c = ops::gpu_begin(gpu);
            for &e in &need[..nn] {
                let eu = e as usize;
                if ready[eu] == 0 {
                    continue;
                }
                let mut at = [0u32; EXPERT_STORE_PARTS];
                let mut fresh = 0 as c_int;
                let slot = ops::expert_store_get_buffer(
                    experts_store,
                    l,
                    e,
                    at.as_mut_ptr(),
                    &raw mut fresh,
                );
                if fresh != 0 {
                    ops::gpu_declare_read(c, slot);
                }
                let mut off = 0 as c_int;
                while off < count[eu] {
                    *tiles.add(nt1) = MoeTile {
                        p: [
                            (*slot).address + u64::from(at[0]),
                            scale_address(l, e, (*slot).address + u64::from(at[1])),
                            (*slot).address + u64::from(at[2]),
                        ],
                        start: (start[eu] + off) as u32,
                        count: (count[eu] - off).min(per) as u32,
                    };
                    nt1 += 1;
                    off += per;
                }
            }
            ops::gpu_select_kernel(c, if gg { K_gg_gather } else { K_gather_mxfp4 });
            ops::gpu_bind_buffer(c, 0, &raw const XQ, 0);
            ops::gpu_bind_buffer(c, 1, &raw const PTOK, 0);
            ops::gpu_bind_buffer(c, 2, gathered, 0);
            ops::gpu_run_kernel(c, [(DIM as u32) / 4 / VEC_ELEMS_PER_TG, np, 1], [256, 1, 1]);

            read_scales(c, l);
            ops::gpu_select_kernel(c, if gg { (*g).up_m } else { K_moe_up_m_q });
            ops::gpu_bind_buffer(c, 0, &raw const TILES, 0);
            ops::gpu_bind_buffer(c, 1, gathered, 0);
            ops::gpu_bind_buffer(c, 2, &raw const PW, 0);
            ops::gpu_bind_buffer(c, 3, &raw const MHH, 0);
            ops::gpu_copy_bytes(c, 4, (&raw const np).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel(c, [nt1 as u32, (INTER as u32) / 64, 1], [128, 1, 1]);

            ops::gpu_select_kernel(c, if gg { (*g).down_m } else { K_moe_down_m });
            ops::gpu_bind_buffer(c, 0, &raw const TILES, 0);
            ops::gpu_bind_buffer(c, 1, &raw const MHH, 0);
            ops::gpu_bind_buffer(c, 2, &raw const YK, 0);
            ops::gpu_copy_bytes(c, 3, (&raw const np).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel(c, [nt1 as u32, (DIM as u32) / 128, 1], [128, 1, 1]);
            model_commit(c);
        }
        let t1 = monotonic_seconds();
        ops::expert_store_wait_for_reads(experts_store, l, need.as_ptr(), nn as c_int);
        let t2 = monotonic_seconds();
        let ph = (&raw mut phase_s).cast::<f64>();
        *ph.add(3) += t1 - t0;
        *ph.add(2) += t2 - t1;
        *ph.add(4) -= t2 - t0;

        *c = ops::gpu_begin(gpu);
        let mut nt2 = 0usize;
        let tiles2 = tiles.add(nt1);
        let tiles_off = nt1 * size_of::<MoeTile>();
        for &e in &need[..nn] {
            let eu = e as usize;
            if split && ready[eu] != 0 {
                continue;
            }
            let mut at = [0u32; EXPERT_STORE_PARTS];
            let mut fresh = 0 as c_int;
            let slot =
                ops::expert_store_get_buffer(experts_store, l, e, at.as_mut_ptr(), &raw mut fresh);
            if fresh != 0 {
                ops::gpu_declare_read(c, slot);
            }
            let mut off = 0 as c_int;
            while off < count[eu] {
                *tiles2.add(nt2) = MoeTile {
                    p: [
                        (*slot).address + u64::from(at[0]),
                        scale_address(l, e, (*slot).address + u64::from(at[1])),
                        (*slot).address + u64::from(at[2]),
                    ],
                    start: (start[eu] + off) as u32,
                    count: (count[eu] - off).min(per) as u32,
                };
                nt2 += 1;
                off += per;
            }
        }
        if !split {
            ops::gpu_select_kernel(c, if gg { K_gg_gather } else { K_gather_mxfp4 });
            ops::gpu_bind_buffer(c, 0, &raw const XQ, 0);
            ops::gpu_bind_buffer(c, 1, &raw const PTOK, 0);
            ops::gpu_bind_buffer(c, 2, gathered, 0);
            ops::gpu_run_kernel(c, [(DIM as u32) / 4 / VEC_ELEMS_PER_TG, np, 1], [256, 1, 1]);
        }
        if nt2 > 0 {
            read_scales(c, l);
            ops::gpu_select_kernel(c, if gg { (*g).up_m } else { K_moe_up_m_q });
            ops::gpu_bind_buffer(c, 0, &raw const TILES, tiles_off);
            ops::gpu_bind_buffer(c, 1, gathered, 0);
            ops::gpu_bind_buffer(c, 2, &raw const PW, 0);
            ops::gpu_bind_buffer(c, 3, &raw const MHH, 0);
            ops::gpu_copy_bytes(c, 4, (&raw const np).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel(c, [nt2 as u32, (INTER as u32) / 64, 1], [128, 1, 1]);

            ops::gpu_select_kernel(c, if gg { (*g).down_m } else { K_moe_down_m });
            ops::gpu_bind_buffer(c, 0, &raw const TILES, tiles_off);
            ops::gpu_bind_buffer(c, 1, &raw const MHH, 0);
            ops::gpu_bind_buffer(c, 2, &raw const YK, 0);
            ops::gpu_copy_bytes(c, 3, (&raw const np).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel(c, [nt2 as u32, (DIM as u32) / 128, 1], [128, 1, 1]);
        }
        ops::gpu_select_kernel(c, K_moe_combine);
        ops::gpu_bind_buffer(c, 0, &raw const YK, 0);
        ops::gpu_bind_buffer(c, 1, &raw const TP, 0);
        ops::gpu_bind_buffer(c, 2, &raw const SHO, 0);
        ops::gpu_bind_buffer(c, 3, &raw const MF, mf_off(b));
        ops::gpu_bind_buffer(
            c,
            4,
            &raw const H1,
            skip as usize * (HC * DIM * STREAM_BYTES) as usize,
        );
        ops::gpu_bind_buffer(c, 5, &raw const HS, hs_off(b));
        ops::gpu_run_kernel(
            c,
            [(DIM as u32) / VEC_ELEMS_PER_TG, m as u32, 1],
            [256, 1, 1],
        );
    }
}

/// Captures the stream-mean attention inputs of layers `TARGET..LAYERS` into `MAINH` for DSpark.
unsafe fn capture(c: *mut GpuCommandBuffer, b: &Batch, l: c_int, end: c_int, keep: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let first = end - keep;
        let r0 = b.row.max(first);
        let r1 = b.row + b.m;
        if opt.draft == 0 || l < TARGET || r1 <= r0 {
            return;
        }
        let part = (l - TARGET) as u32;
        ops::gpu_select_kernel(c, K_hc_mean);
        ops::gpu_bind_buffer(
            c,
            0,
            &raw const HS,
            (r0 as usize) * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize),
        );
        ops::gpu_bind_buffer(
            c,
            1,
            &raw const MAINH,
            ((r0 - first) as usize) * 3 * (DIM as usize) * F32_BYTES,
        );
        ops::gpu_copy_bytes(c, 2, (&raw const part).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(
            c,
            [(DIM as u32) / VEC_ELEMS_PER_TG, (r1 - r0) as u32, 1],
            [256, 1, 1],
        );
    }
}

/// Projects and normalizes captured hidden states `MAINH` into `MXQ` for DSpark key updates.
unsafe fn draft_inputs(c: *mut GpuCommandBuffer, rows: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        quant(
            c,
            &raw const MAINH,
            &raw const MAINH,
            (rows as usize) * 3 * (DIM as usize),
        );
        linear(
            c,
            LinearArgs {
                w: &raw const main_proj,
                m: rows,
                input: &raw const MAINH,
                in_off: 0,
                lda: (3 * DIM) as u32,
                out: &raw const MXA,
                out_off: 0,
                ldy: DIM as u32,
                round: 1,
            },
        );
        let n = DIM as u32;
        ops::gpu_select_kernel(c, K_rmsnorm);
        ops::gpu_bind_buffer(c, 0, &raw const MXA, 0);
        ops::gpu_bind_buffer(c, 1, &raw const main_norm, 0);
        ops::gpu_bind_buffer(c, 2, &raw const MXN, 0);
        ops::gpu_bind_buffer(c, 3, &raw const MXQ, 0);
        ops::gpu_copy_bytes(c, 4, (&raw const n).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(c, [rows as u32, 1, 1], [1024, 1, 1]);
    }
}

/// Bytes of a quantized draft key in its BF16 window representation.
const DRAFT_KEY_BYTES: usize = HEAD_DIM as usize * BF16_BYTES;
/// Each stage can verify a full row batch before acceptance.
const DRAFT_PENDING_BYTES: usize = FEW as usize * DRAFT_KEY_BYTES;

// The capture buffer is free once the draft input projection has consumed it.
const _: () = assert!(
    DRAFTS as usize * DRAFT_PENDING_BYTES <= WINDOW as usize * 3 * DIM as usize * F32_BYTES
);

/// Writes committed draft keys to the window or stages speculative keys until acceptance.
///
/// # Safety
/// The pass owns the command buffer and all active draft projections and rings.
unsafe fn draft_window(
    c: *mut GpuCommandBuffer,
    ring: *const Buf,
    r0: c_int,
    rows: c_int,
    p0: c_int,
    d: c_int,
) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let staged = verifying != 0;
        let wp = Win {
            pos: p0 as u32,
            base: if staged { p0 as u32 } else { 0 },
            modulus: if staged { LINEAR_MOD } else { WINDOW as u32 },
        };
        ops::gpu_select_kernel(c, K_kv_window);
        ops::gpu_bind_buffer(
            c,
            0,
            &raw const KV,
            (r0 as usize) * (HEAD_DIM as usize) * F32_BYTES,
        );
        ops::gpu_bind_buffer(c, 1, &raw const (*draft_ptr(d)).kv_norm, 0);
        ops::gpu_bind_buffer(c, 2, &raw const cs_base, 0);
        if staged {
            debug_assert!(rows <= FEW);
            ops::gpu_bind_buffer(c, 3, &raw const MAINH, d as usize * DRAFT_PENDING_BYTES);
        } else {
            ops::gpu_bind_buffer(c, 3, ring, 0);
        }
        ops::gpu_copy_bytes(c, 4, (&raw const wp).cast::<c_void>(), size_of::<Win>());
        ops::gpu_run_kernel(c, [rows as u32, 1, 1], [512, 1, 1]);
    }
}

/// Updates every draft stage's window key ring for `rows` positions starting at `p0` and syncs.
unsafe fn draft_keys(c: *mut GpuCommandBuffer, rows: c_int, p0: c_int) {
    // SAFETY: Single engine thread updates `D[..].ring` from `MAINH`.
    unsafe {
        work_capacity(rows);
        *c = ops::gpu_begin(gpu);
        draft_inputs(c, rows);
        for d in 0..DRAFTS {
            let dp = draft_ptr(d);
            linear(
                c,
                LinearArgs {
                    w: &raw const (*dp).wkv,
                    m: rows,
                    input: &raw const MXQ,
                    in_off: 0,
                    lda: DIM as u32,
                    out: &raw const KV,
                    out_off: 0,
                    ldy: HEAD_DIM as u32,
                    round: 1,
                },
            );
            draft_window(c, &raw const (*dp).ring, 0, rows, p0, d);
        }
        model_commit(c);
        model_sync();
    }
}

/// Appends draft-stage window key updates for `m` committed decode step rows into `c`.
unsafe fn draft_encode_step(c: *mut GpuCommandBuffer, m: c_int, pos: c_int) {
    // SAFETY: Single engine thread encodes onto open command buffer `c`.
    unsafe {
        draft_inputs(c, m);
        let states_ptr = (&raw const row_state).cast::<*mut State>();
        let pos_ptr = (&raw const row_pos).cast::<c_int>();
        for d in 0..DRAFTS {
            let dp = draft_ptr(d);
            linear(
                c,
                LinearArgs {
                    w: &raw const (*dp).wkv,
                    m,
                    input: &raw const MXQ,
                    in_off: 0,
                    lda: DIM as u32,
                    out: &raw const KV,
                    out_off: 0,
                    ldy: HEAD_DIM as u32,
                    round: 1,
                },
            );
            if nrows != 0 {
                for r in 0..m {
                    let st = *states_ptr.add(r as usize);
                    draft_window(
                        c,
                        &raw const (*st).dring[d as usize],
                        r,
                        1,
                        *pos_ptr.add(r as usize),
                        d,
                    );
                }
            } else {
                draft_window(c, &raw const (*dp).ring, 0, m, pos, d);
            }
        }
    }
}

/// Reads `m` BF16 token embeddings into `EROW`, substituting encoded image rows where `token < 0`.
unsafe fn embed_read(tokens: *const c_int, m: c_int, row: c_int, pos: c_int) {
    // SAFETY: `EROW` and `MF` cover `m` rows; `tokens` has `m` readable entries.
    unsafe {
        let mut stack_t = [0i64; FEW as usize];
        let t = if m <= FEW {
            stack_t.as_mut_ptr()
        } else {
            memory_host_alloc_required(work_slot, (m as usize) * size_of::<i64>()).cast::<i64>()
        };
        for i in 0..m as usize {
            let tok = *tokens.add(i);
            *t.add(i) = i64::from(if tok < 0 { IMAGE_TOKEN } else { tok });
        }
        ops::io_read_rows(
            embed_t.fd,
            embed_t.off,
            (DIM * 2) as u32,
            t.cast_const(),
            m,
            EROW.ptr,
        );
        if m > FEW {
            memory_host_free(work_slot, t.cast::<c_void>());
        }
        let row_bytes = (DIM as usize) * BF16_BYTES;
        for i in 0..m as usize {
            if *tokens.add(i) < 0 {
                ptr::copy_nonoverlapping(
                    image_row(pos + i as c_int).cast::<u8>(),
                    EROW.ptr.add(i * row_bytes),
                    row_bytes,
                );
            }
            let pre = MF
                .ptr
                .cast::<f32>()
                .add(((row as usize) + i) * (MIX as usize));
            *pre = 1.0;
            *pre.add(1) = 0.0;
            *pre.add(2) = 0.0;
            *pre.add(3) = 0.0;
        }
    }
}

/// Broadcasts `m` BF16 rows from `EROW` into the four residual streams of `HS` starting at `row`.
unsafe fn embed_encode(c: *mut GpuCommandBuffer, m: c_int, row: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        ops::gpu_select_kernel(c, K_embed);
        ops::gpu_bind_buffer(c, 0, &raw const EROW, 0);
        ops::gpu_bind_buffer(
            c,
            1,
            &raw const HS,
            (row as usize) * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize),
        );
        ops::gpu_run_kernel(
            c,
            [(DIM as u32) / VEC_ELEMS_PER_TG, m as u32, 1],
            [256, 1, 1],
        );
    }
}

/// Reads and uploads one batch of `m` embeddings into `HS`, optionally syncing afterward.
unsafe fn embed_rows(
    c: *mut GpuCommandBuffer,
    tokens: *const c_int,
    m: c_int,
    row: c_int,
    pos: c_int,
    sync_after: bool,
) {
    // SAFETY: Single engine thread manages `EROW` and `c`.
    unsafe {
        embed_read(tokens, m, row, pos);
        *c = ops::gpu_begin(gpu);
        embed_encode(c, m, row);
        model_commit(c);
        if sync_after {
            model_sync();
        }
    }
}

/// Captures destination pointers and claims host read scratch before launching `read_rows`.
unsafe fn rows_begin(rows: *mut Rows) {
    // SAFETY: Caller supplies a valid stack `Rows` struct whose `n` is initialized.
    unsafe {
        let ec = (&raw const EC).cast::<Buf>();
        let es = (&raw const ES).cast::<Buf>();
        for e in 0..2usize {
            (*rows).codes[e] = (*ec.add(e)).ptr;
            (*rows).scales[e] = (*es.add(e)).ptr;
        }
        (*rows).owner = work_slot;
        (*rows).reserved = row_scratch((*rows).n);
        if !(*rows).owner.is_null() && memory_wait_for_claim((*rows).owner, (*rows).reserved) == 0 {
            die_msg("model-memory budget cannot fit Engram read workspace");
        }
    }
}

/// Releases the host read scratch reserved by [`rows_begin`].
unsafe fn rows_end(rows: *mut Rows) {
    // SAFETY: Balanced with a prior successful `rows_begin`.
    unsafe {
        if !(*rows).owner.is_null() {
            memory_release((*rows).owner, (*rows).reserved);
        }
    }
}

/// Background worker reading both Engram layers' tables and leaving each completion group.
extern "C" fn read_rows(ctx: *mut c_void) {
    // SAFETY: Caller keeps `Rows` and target buffers alive until both groups are waited on.
    unsafe {
        let r = &*ctx.cast::<Rows>();
        for e in 0..2usize {
            engram_read(e as c_int, r.rows, r.n, r.codes[e], r.scales[e]);
            ops::threads_group_leave(r.read[e]);
        }
    }
}

/// Encodes layer `l` up through router signaling and the overlapping dense shared expert.
unsafe fn front_encode(c: *mut GpuCommandBuffer, b: &Batch, l: c_int) -> u64 {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        if l == 0 {
            embed_encode(c, b.m, b.row);
        }
        if l == ENGRAM_FIRST_LAYER || l == ENGRAM_SECOND_LAYER {
            engram(c, b, l);
            if opt.dump_fd >= 0 {
                model_commit(c);
                model_sync();
                let count = (HC * DIM) as usize;
                write_fd_or_die(
                    opt.dump_fd,
                    stream_floats(&raw const HS, 0, count).cast::<c_void>(),
                    count * F32_BYTES,
                    "dump failed",
                );
                *c = ops::gpu_begin(gpu);
            }
        }
        capture(c, b, l, 1, 1);
        attention(c, b, l);
        ffn_front(c, b, l, None, 0);
        let v = ops::gpu_signal(c, event);
        shared_expert(c, b.m, layer_ptr(l), Some(l));
        // All backbone taps are ready. Overlap key projection with the last expert reads.
        if opt.draft != 0 && l == LAYERS - 1 {
            draft_encode_step(c, b.m, b.pos);
        }
        v
    }
}

/// Opens, encodes, and commits layer `l`'s front command buffer, returning its router signal.
unsafe fn layer_front(c: *mut GpuCommandBuffer, b: &Batch, l: c_int) -> u64 {
    // SAFETY: Single engine thread opens and commits `c`.
    unsafe {
        *c = begin_ds_cmd(b.m);
        let v = front_encode(c, b, l);
        model_commit(c);
        v
    }
}

/// Encodes layer `l`'s front into a detached command buffer without enqueueing it yet.
unsafe fn front_ahead(b: &Batch, l: c_int, signal: *mut u64) -> GpuCommandBuffer {
    // SAFETY: Single engine thread creates and encodes detached buffer `front`.
    unsafe {
        let mut front = begin_ds_detached(b.m);
        *signal = front_encode(&raw mut front, b, l);
        front
    }
}

/// Encodes one full resident backbone layer with GPU-side expert resolution and zero CPU sync.
unsafe fn encode_fast_layer(c: *mut GpuCommandBuffer, b: &Batch, l: c_int) {
    // SAFETY: All experts of layer `l` are held and mapped in `LAYER_ADDRS`.
    unsafe {
        if l == 0 {
            embed_encode(c, b.m, b.row);
        }
        if l == ENGRAM_FIRST_LAYER || l == ENGRAM_SECOND_LAYER {
            engram(c, b, l);
        }
        capture(c, b, l, 1, 1);
        attention(c, b, l);
        ffn_front(c, b, l, None, 0);
        shared_expert(c, b.m, layer_ptr(l), Some(l));
        let eo = (l as usize) * ETAB_STRIDE;
        let addr_off = (l as usize) * (EXPERTS as usize) * size_of::<LayerExpertAddr>();
        let rt_off = (l as usize) * (FEW as usize) * RT_ROW_INTS * size_of::<c_int>();
        let topk = TOPK as u32;
        if b.m == 1 {
            ops::gpu_select_kernel(c, K_resolve_experts_row);
            ops::gpu_bind_buffer(c, 0, &raw const RT, 0);
            ops::gpu_bind_buffer(c, 1, &raw const LAYER_ADDRS, addr_off);
            ops::gpu_bind_buffer(c, 2, &raw const ETAB, eo);
            ops::gpu_bind_buffer(c, 3, &raw const FAST_RT, rt_off);
            ops::gpu_copy_bytes(c, 4, (&raw const topk).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel(c, [1, 1, 1], [32, 1, 1]);
            experts_go(c, l, 0, eo, mf_off(b), hs_off(b), 0);
        } else {
            let ind_off = (l as usize) * INDIRECT_WORDS_PER_LAYER * size_of::<u32>();
            let g = gk_ptr(l);
            let gg = (*g).up_g != 0;
            let rp = ResolveParams {
                m: b.m as u32,
                topk,
                num_experts: EXPERTS as u32,
                up_x: (INTER as u32) / 32,
                down_x: (DIM as u32) / 32,
                copy_rt: 1,
                grp_div: 1,
            };
            ops::gpu_select_kernel(c, K_resolve_expert_groups);
            ops::gpu_bind_buffer(c, 0, &raw const RT, 0);
            ops::gpu_bind_buffer(c, 1, &raw const LAYER_ADDRS, addr_off);
            ops::gpu_bind_buffer(c, 2, &raw const ETAB, eo);
            ops::gpu_bind_buffer(c, 3, &raw const INDIRECT, ind_off);
            ops::gpu_bind_buffer(c, 4, &raw const FAST_RT, rt_off);
            ops::gpu_copy_bytes(
                c,
                5,
                (&raw const rp).cast::<c_void>(),
                size_of::<ResolveParams>(),
            );
            ops::gpu_run_kernel(c, [1, 1, 1], [32, 1, 1]);

            read_scales(c, l);
            ops::gpu_select_kernel(c, if gg { (*g).up_g } else { K_moe_up_g });
            ops::gpu_bind_buffer(c, 0, &raw const ETAB, eo);
            ops::gpu_bind_buffer(c, 1, &raw const XQ, 0);
            ops::gpu_bind_buffer(c, 2, &raw const MH, 0);
            ops::gpu_copy_bytes(c, 3, (&raw const topk).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel_indirect(c, &raw const INDIRECT, ind_off, [256, 1, 1]);

            ops::gpu_select_kernel(c, if gg { (*g).down_g } else { K_moe_down_g });
            ops::gpu_bind_buffer(c, 0, &raw const ETAB, eo);
            ops::gpu_bind_buffer(c, 1, &raw const MH, 0);
            ops::gpu_bind_buffer(c, 2, &raw const PARTS, 0);
            ops::gpu_copy_bytes(c, 3, (&raw const topk).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel_indirect(
                c,
                &raw const INDIRECT,
                ind_off + 3 * size_of::<u32>(),
                [256, 1, 1],
            );
            experts_sum_m(
                c,
                b.m,
                mf_off(b),
                hs_off(b),
                topk,
                &raw const MF,
                &raw const HS,
            );
        }
    }
}

/// Credits resident expert cache hits and live routing telemetry after a zero-sync fast step.
unsafe fn record_fast_stats(b: &Batch) {
    // SAFETY: GPU work populating `FAST_RT` has completed via `model_sync`.
    unsafe {
        let m = b.m;
        let stats = expert_stats();
        for l in 0..LAYERS {
            let rt = FAST_RT
                .ptr
                .cast::<c_int>()
                .add((l as usize) * (FEW as usize) * RT_ROW_INTS);
            let mut used = [false; EXPERTS as usize];
            let mut need = [0 as c_int; EXPERTS as usize];
            let mut nn = 0usize;
            for r in 0..m as usize {
                for k in 0..TOPK as usize {
                    let e = *rt.add(r * RT_ROW_INTS + k);
                    used[e as usize] = true;
                    (*stats).row_own += 1;
                    let out_row = b.row + r as c_int;
                    if out_row < FEW {
                        let id_slot = (&raw mut route_id)
                            .cast::<[[u16; TOPK as usize]; LAYERS as usize]>()
                            .add(out_row as usize)
                            .cast::<[u16; TOPK as usize]>()
                            .add(l as usize)
                            .cast::<u16>()
                            .add(k);
                        let from_slot = (&raw mut route_from)
                            .cast::<[[u8; TOPK as usize]; LAYERS as usize]>()
                            .add(out_row as usize)
                            .cast::<[u8; TOPK as usize]>()
                            .add(l as usize)
                            .cast::<u8>()
                            .add(k);
                        let step_slot = (&raw mut route_step)
                            .cast::<[u64; LAYERS as usize]>()
                            .add(out_row as usize)
                            .cast::<u64>()
                            .add(l as usize);
                        *id_slot = e as u16;
                        *from_slot = 0;
                        *step_slot = route_steps;
                    }
                }
            }
            for (e, &flag) in used.iter().enumerate() {
                if flag {
                    need[nn] = e as c_int;
                    nn += 1;
                }
            }
            (*stats).row_unique += nn as u64;
            ops::expert_store_count_use(experts_store, l, need.as_ptr(), nn as c_int);
        }
    }
}

/// Runs `m <= FEW` decode, batched-decode, or verification rows at positions starting at `pos`.
///
/// Ages and resizes the expert store via `pass_guard`, or via `ops` in standalone unit tests.
unsafe fn age_pass(pass_guard: &mut Option<&mut MoePassGuard<'_, DeepSeekStore>>) {
    if let Some(guard) = pass_guard.as_deref_mut() {
        guard.age_and_resize_now();
    } else {
        // SAFETY: Isolated unit test path without a live `EngineModel` guard.
        unsafe { ops::expert_store_age_and_resize(experts_store) };
    }
}

/// Selects the 3-commit zero-sync fast path when all `LAYERS` are fully resident and reachable;
/// otherwise overlaps layer `0` commit before `age_and_resize_now` and pipelines each
/// layer's detached front command buffer with the current layer's routed experts.
pub(super) unsafe fn step_rows(
    c: *mut GpuCommandBuffer,
    tokens: *const c_int,
    m: c_int,
    pos: c_int,
    mut pass_guard: Option<&mut MoePassGuard<'_, DeepSeekStore>>,
) {
    // SAFETY: Single engine thread runs pass scheduling, Engram reader lifetime, and GPU submits.
    unsafe {
        for i in 0..m as usize {
            if *tokens.add(i) < 0 {
                die_msg(&format!(
                    "an image's token outside a prompt's batch (position {})",
                    pos + i as c_int
                ));
            }
        }
        route_steps += 1;
        if nrows == 0 && pos + m > opt.ctx {
            let ctx = opt.ctx;
            die_msg(&format!("context full ({ctx} tokens)"));
        }
        if nrows == 0 {
            state_prepare_write(active, pos, m + 1);
        }
        request_capacity(m);
        let ph = (&raw mut phase_s).cast::<f64>();
        let mut ts = monotonic_seconds();
        let mut rows = [[[0i64; ENGRAM_ROWS as usize]; 2]; FEW as usize];
        let states_ptr = (&raw const row_state).cast::<*mut State>();
        let pos_ptr = (&raw const row_pos).cast::<c_int>();
        for (i, row_slot) in rows.iter_mut().enumerate().take(m as usize) {
            if nrows != 0 {
                history = (*(*states_ptr.add(i))).history.as_mut_ptr();
            }
            let p = if nrows != 0 {
                *pos_ptr.add(i)
            } else {
                pos + i as c_int
            };
            engram_hash(*tokens.add(i), p, &raw mut *row_slot);
        }
        let mut rr = Rows {
            rows: rows.as_ptr(),
            n: m,
            read: [ops::threads_group_new(), ops::threads_group_new()],
            owner: ptr::null_mut(),
            reserved: 0,
            codes: [ptr::null_mut(); 2],
            scales: [ptr::null_mut(); 2],
        };
        rows_begin(&raw mut rr);
        for grp in rr.read {
            ops::threads_group_enter(grp);
        }
        ops::threads_async(
            ptr::null_mut(),
            ThreadsPriority::Interactive,
            (&raw mut rr).cast::<c_void>(),
            read_rows,
        );
        embed_read(tokens, m, 0, pos);
        *ph += monotonic_seconds() - ts;

        let b = Batch { m, pos, row: 0 };
        let ahead = opt.dump_fd < 0;
        let can_fast = ds_opt().substitute <= 0.0 && opt.routes_fd < 0 && opt.dump_fd < 0;
        let mut aged = false;
        let fast_ptr = (&raw mut step_layer_fast).cast::<u8>();
        if can_fast && ops::expert_store_slot_count(experts_store) >= LAYERS * EXPERTS {
            ts = monotonic_seconds();
            age_pass(&mut pass_guard);
            *ph.add(5) += monotonic_seconds() - ts;
            aged = true;
            let mut all_fast = true;
            let mut fast_gen = [0u64; LAYERS as usize];
            for (l, gen_slot) in fast_gen.iter_mut().enumerate() {
                let reachable = ops::expert_store_layer_is_reachable(
                    experts_store,
                    l as c_int,
                    &raw mut *gen_slot,
                );
                *fast_ptr.add(l) = reachable as u8;
                if reachable == 0 {
                    all_fast = false;
                }
            }
            if all_fast {
                let te = monotonic_seconds();
                for (l, &layer_gen) in fast_gen.iter().enumerate() {
                    refresh_layer_addrs(l as c_int, layer_gen);
                    hold_layer_if_needed(l as c_int);
                }
                *c = begin_ds_cmd(m);
                encode_fast_layer(c, &b, 0);
                model_commit(c);
                let mut tw = monotonic_seconds();
                pass_wait_group(rr.read[0]);
                *ph += monotonic_seconds() - tw;
                *c = begin_ds_cmd(m);
                for l in ENGRAM_FIRST_LAYER..ENGRAM_SECOND_LAYER {
                    encode_fast_layer(c, &b, l);
                }
                model_commit(c);
                tw = monotonic_seconds();
                pass_wait_group(rr.read[1]);
                *ph += monotonic_seconds() - tw;
                *c = begin_ds_cmd(m);
                for l in ENGRAM_SECOND_LAYER..LAYERS {
                    encode_fast_layer(c, &b, l);
                }
                hc_pre_norm(
                    c,
                    m,
                    &raw const HS,
                    0,
                    &raw const MF,
                    0,
                    &raw const final_norm,
                );
                head_out(c, m, &raw const logits);
                if opt.draft != 0 {
                    draft_encode_step(c, m, pos);
                }
                model_commit(c);
                *ph.add(4) += monotonic_seconds() - te;
                let ta = monotonic_seconds();
                model_sync();
                record_fast_stats(&b);
                held_release();
                *ph.add(1) += monotonic_seconds() - ta;
                ptr::write_bytes(fast_ptr, 0, LAYERS as usize);
                for grp in rr.read {
                    ops::threads_group_free(grp);
                }
                rows_end(&raw mut rr);
                return;
            }
        }

        let mut pending = [[None; DISTANCES]; DISTANCES];
        let mut planner = (full_ahead(m) && opt.routes_fd < 0 && ds_opt().substitute <= 0.0)
            .then(ReadPlanner::new);
        let mut sig = layer_front(c, &b, 0);
        let mut next = 0u64;
        if !aged {
            ts = monotonic_seconds();
            age_pass(&mut pass_guard);
            *ph.add(5) += monotonic_seconds() - ts;
            if can_fast && ops::expert_store_mapped_count(experts_store) >= EXPERTS {
                let mut fast_gen = 0u64;
                for l in 1..LAYERS {
                    *fast_ptr.add(l as usize) =
                        ops::expert_store_layer_is_reachable(experts_store, l, &raw mut fast_gen)
                            as u8;
                }
            }
        }
        if (m == 1 || verifying != 0)
            && nrows == 0
            && other_passes == 0
            && opt.routes_fd < 0
            && ds_opt().substitute <= 0.0
        {
            // The completed routes stay unchanged until the next router result.
            let steps = &raw const route_step;
            let ids = &raw const route_id;
            prediction::remember_routes(
                active as usize,
                pos,
                route_steps,
                &*steps,
                &*ids,
                ops::expert_store_slot_count(experts_store) as usize,
            );
            prediction::with_reuse_credit(|credit| {
                ops::credit_neighbors(experts_store, credit, None)
            });
        } else {
            prediction::break_sequence();
        }
        for l in 0..LAYERS {
            let mut front = if ahead && l + 1 < LAYERS {
                front_ahead(&b, l + 1, &raw mut next)
            } else {
                empty_cmd()
            };
            let mut t0 = monotonic_seconds();
            if need_residual_pred(m, l) {
                let mut keep = [0 as c_int; (FEW * KEEP) as usize];
                let mut first = [0 as c_int; (FEW * KEEP) as usize];
                let mut nk = 0usize;
                let pc = PC.ptr.cast::<c_int>();
                model_wait_signal(sig - 1);
                if opt.routes_fd < 0 {
                    forecast_keep(m, l);
                }
                for r in 0..m as usize {
                    for k in 0..KEEP as usize {
                        keep[nk] = *pc.add(r * (PREDICT as usize) + k);
                        nk += 1;
                    }
                }
                // Give the highest-ranked expert of each row the first spare SSD lane.
                let nf = if let Some(plan) = planner.as_mut() {
                    plan_reads(plan, l, 0, m, &mut first)
                } else {
                    rank_predictions(pc, m, 0, AHEAD as usize, first.as_mut_ptr()) as usize
                };
                read_residual_ahead(l, &keep[..nk], &first[..nf], INFLIGHT * m);
            }
            model_wait_signal(sig);
            held_release();
            *ph.add(1) += monotonic_seconds() - t0;

            if planner.is_none() && full_ahead(m) && opt.routes_fd < 0 {
                let rows = m as usize;
                track_predictions(
                    &mut pending,
                    l as usize,
                    rows,
                    core::slice::from_raw_parts(RT.ptr.cast::<c_int>(), rows * RT_ROW_INTS),
                    core::slice::from_raw_parts(
                        PR.ptr.cast::<c_int>(),
                        DISTANCES * rows * PREDICT as usize,
                    ),
                    core::slice::from_raw_parts(fast_ptr, LAYERS as usize),
                    |target, expert| {
                        ops::expert_store_locate(experts_store, target, expert)
                            != ExpertPlace::OnSsd
                    },
                );
            }

            t0 = monotonic_seconds();
            if opt.routes_fd >= 0 {
                write_fd_or_die(
                    opt.routes_fd,
                    RT.ptr.cast::<c_void>(),
                    (TOPK as usize) * F32_BYTES,
                    "routes: write failed",
                );
                write_fd_or_die(
                    opt.routes_fd,
                    PR.ptr.cast::<c_void>(),
                    2 * (PREDICT as usize) * F32_BYTES,
                    "routes: write failed",
                );
                write_fd_or_die(
                    opt.routes_fd,
                    PT.ptr.cast::<c_void>(),
                    (PREDICT as usize) * F32_BYTES,
                    "routes: write failed",
                );
                write_fd_or_die(
                    opt.routes_fd,
                    GL.ptr.cast::<c_void>(),
                    (EXPERTS as usize) * F32_BYTES,
                    "routes: write failed",
                );
            }
            routed_rows(
                c,
                &b,
                l,
                RoutedRowsArgs {
                    ahead: AHEAD,
                    inflight: INFLIGHT,
                    approx: ds_opt().substitute > 0.0,
                    may_split: ahead,
                },
                planner.as_mut(),
            );
            if l == LAYERS - 1 {
                hc_pre_norm(
                    c,
                    m,
                    &raw const HS,
                    0,
                    &raw const MF,
                    0,
                    &raw const final_norm,
                );
                head_out(c, m, &raw const logits);
            }
            if !(*c).buffer.is_null() {
                model_commit(c);
            }
            if l == 0 || l == ENGRAM_SECOND_LAYER - 1 {
                let tw = monotonic_seconds();
                pass_wait_group(rr.read[usize::from(l == ENGRAM_SECOND_LAYER - 1)]);
                *ph += monotonic_seconds() - tw;
            }
            if !front.buffer.is_null() {
                model_commit(&raw mut front);
            }
            *ph.add(4) += monotonic_seconds() - t0;
            if !ahead {
                model_sync();
                if opt.dump_fd >= 0 {
                    let count = (HC * DIM) as usize;
                    write_fd_or_die(
                        opt.dump_fd,
                        stream_floats(&raw const H1, 0, count).cast::<c_void>(),
                        count * F32_BYTES,
                        "dump failed",
                    );
                    write_fd_or_die(
                        opt.dump_fd,
                        stream_floats(&raw const HS, 0, count).cast::<c_void>(),
                        count * F32_BYTES,
                        "dump failed",
                    );
                    write_fd_or_die(
                        opt.dump_fd,
                        RT.ptr.cast::<c_void>(),
                        DUMP_ROUTE_BYTES,
                        "dump failed",
                    );
                }
                if l + 1 < LAYERS {
                    next = layer_front(c, &b, l + 1);
                }
            }
            sig = next;
        }
        let ta = monotonic_seconds();
        model_sync();
        held_release();
        *ph.add(1) += monotonic_seconds() - ta;
        ptr::write_bytes(fast_ptr, 0, LAYERS as usize);
        for grp in rr.read {
            ops::threads_group_free(grp);
        }
        rows_end(&raw mut rr);
    }
}

/// Accumulates deltas from `before` to current store counters into `sum`.
unsafe fn stats_add(sum: *mut ExpertStoreCounts, before: &ExpertStoreCounts) {
    // SAFETY: Caller supplies writable `sum` and valid `experts_store`.
    unsafe {
        let cur = &*expert_stats();
        (*sum).hits += cur.hits - before.hits;
        (*sum).misses += cur.misses - before.misses;
        (*sum).prefetch_hits += cur.prefetch_hits - before.prefetch_hits;
        (*sum).prefetches += cur.prefetches - before.prefetches;
        (*sum).bytes += cur.bytes - before.bytes;
        (*sum).evictions += cur.evictions - before.evictions;
        (*sum).late += cur.late - before.late;
        (*sum).cancelled += cur.cancelled - before.cancelled;
        (*sum).substituted += cur.substituted - before.substituted;
        (*sum).remaps += cur.remaps - before.remaps;
        (*sum).given_back += cur.given_back - before.given_back;
        (*sum).read_s += cur.read_s - before.read_s;
        (*sum).row_own += cur.row_own - before.row_own;
        (*sum).row_ahead += cur.row_ahead - before.row_ahead;
        (*sum).row_late += cur.row_late - before.row_late;
        (*sum).row_sub += cur.row_sub - before.row_sub;
        (*sum).row_ssd += cur.row_ssd - before.row_ssd;
        (*sum).row_unique += cur.row_unique - before.row_unique;
    }
}

/// Executes [`step_rows`] and credits decode timing and expert cache statistics.
unsafe fn step(
    c: *mut GpuCommandBuffer,
    tokens: *const c_int,
    m: c_int,
    pos: c_int,
    pass_guard: Option<&mut MoePassGuard<'_, DeepSeekStore>>,
) {
    // SAFETY: Single engine thread updates decode statistics around `step_rows`.
    unsafe {
        let c0 = *expert_stats();
        let g0 = gpu_times(gpu).busy_seconds;
        let t0 = monotonic_seconds();
        step_rows(c, tokens, m, pos, pass_guard);
        stats_add(&raw mut decode_stats, &c0);
        decode_rows += m as u64;
        decode_gpu_s += gpu_times(gpu).busy_seconds - g0;
        decode_s += monotonic_seconds() - t0;
    }
}

/// Returns whether batch `b` at layer `l` straddles the active prefix snapshot position.
#[inline]
unsafe fn prefix_batch(b: &Batch, l: c_int) -> bool {
    // SAFETY: Single engine thread reads per-pass `prefix_capture`.
    unsafe {
        prefix_capture.at > b.pos
            && prefix_capture.at <= b.pos + b.m
            && (prefix_capture.encoder_only == 0 || l <= ENCODER_LAST_LAYER)
    }
}

/// Initializes prefix snapshot capture buffers for position `at` during a prefill from `pos`.
unsafe fn prefix_prepare(at: c_int, pos: c_int, dst: *mut u8) {
    // SAFETY: When `at >= 0`, `dst` holds at least `saved_bytes()` writable bytes.
    unsafe {
        prefix_capture = PrefixCapture::inactive();
        prefix_capture.at = at;
        if at < 0 {
            return;
        }
        let ring_cap = ring_rows() as u32;
        prefix_capture.encoder_only =
            c_int::from(ced_compact != 0 && ced_first + ring_cap > at as u32);
        let mut tap_first = if at > WINDOW { at - WINDOW } else { 0 };
        if tap_first < pos {
            tap_first = pos;
        }
        prefix_capture.tap_first = tap_first;
        let total = saved_bytes();
        ptr::write_bytes(dst, 0, total);
        let mut p = dst;
        for l in 0..LAYERS as usize {
            let y = layer_ptr(l as c_int);
            prefix_capture.ring[l] = p;
            p = p.add((*y).ring.size);
            if (*y).kv_source != 0 {
                prefix_capture.cstate[l] = p;
                p = p.add((*y).cstate.size);
            }
        }
        if opt.draft != 0 {
            let mut rings = [ptr::null_mut(); DRAFTS as usize];
            for (d, ring) in rings.iter_mut().enumerate() {
                let dp = draft_ptr(d as c_int);
                *ring = p;
                p = p.add((*dp).ring.size);
                if prefix_capture.encoder_only == 0 {
                    let pdr = (&raw mut prefix_drings).cast::<Buf>().add(d);
                    if (*pdr).obj.is_null() {
                        *pdr = zeros((*dp).ring.size);
                    }
                    ptr::copy_nonoverlapping((*dp).ring.ptr, (*pdr).ptr, (*dp).ring.size);
                }
            }
            prefix_capture.dring = rings;
        }
        prefix_capture.history = p;
        if opt.draft != 0 && prefix_capture.encoder_only == 0 && prefix_taps.obj.is_null() {
            prefix_taps = zeros((WINDOW as usize) * 3 * (DIM as usize) * F32_BYTES);
        }
    }
}

/// Copies pre-batch rolling ring and compressor state before a prefix-crossing batch runs.
unsafe fn prefix_before(b: &Batch, l: c_int) {
    // SAFETY: Previous batch's attention is synchronized before copying rolling buffers.
    unsafe {
        if !prefix_batch(b, l) {
            return;
        }
        let y = layer_ptr(l);
        let lu = l as usize;
        ptr::copy_nonoverlapping((*y).ring.ptr, prefix_capture.ring[lu], (*y).ring.size);
        if (*y).kv_source != 0 {
            ptr::copy_nonoverlapping((*y).cstate.ptr, prefix_capture.cstate[lu], (*y).cstate.size);
        }
    }
}

/// Captures DSpark stream-mean hidden inputs falling inside `[tap_first, prefix_capture.at)`.
unsafe fn prefix_inputs(c: *mut GpuCommandBuffer, b: &Batch, l: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        if prefix_capture.at < 0 || prefix_capture.encoder_only != 0 || opt.draft == 0 || l < TARGET
        {
            return;
        }
        let first = b.pos.max(prefix_capture.tap_first);
        let end = (b.pos + b.m).min(prefix_capture.at);
        if first >= end {
            return;
        }
        let part = (l - TARGET) as u32;
        ops::gpu_select_kernel(c, K_hc_mean);
        ops::gpu_bind_buffer(
            c,
            0,
            &raw const HS,
            ((b.row + first - b.pos) as usize)
                * (HC as usize)
                * (DIM as usize)
                * (STREAM_BYTES as usize),
        );
        ops::gpu_bind_buffer(
            c,
            1,
            &raw const prefix_taps,
            ((first - prefix_capture.tap_first) as usize) * 3 * (DIM as usize) * F32_BYTES,
        );
        ops::gpu_copy_bytes(c, 2, (&raw const part).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(
            c,
            [(DIM as u32) / VEC_ELEMS_PER_TG, (end - first) as u32, 1],
            [256, 1, 1],
        );
    }
}

/// Merges post-attention rolling rows up to `prefix_capture.at` into the snapshot buffer.
unsafe fn prefix_after(b: &Batch, l: c_int) {
    // SAFETY: Current batch's attention is synchronized before copying from `WIN`/`CK`/`CS`.
    unsafe {
        if !prefix_batch(b, l) {
            return;
        }
        let y = layer_ptr(l);
        let lu = l as usize;
        let ring_cap = ring_rows();
        let pending_cap = pending_rows();
        let key_bytes = (HEAD_DIM as usize) * BF16_BYTES;
        let first = (prefix_capture.at - ring_cap).max(b.pos);
        let base = if b.pos >= WINDOW - 1 {
            b.pos - (WINDOW - 1)
        } else {
            0
        };
        for p in first..prefix_capture.at {
            let src = if b.m == 1 {
                (*y).ring.ptr.add(((p % ring_cap) as usize) * key_bytes)
            } else {
                WIN.ptr.add(((p - base) as usize) * key_bytes)
            };
            let dst = prefix_capture.ring[lu].add(((p % ring_cap) as usize) * key_bytes);
            ptr::copy_nonoverlapping(src, dst, key_bytes);
        }
        if (*y).kv_source != 0 && (*y).ratio == 2 {
            let first_c = (prefix_capture.at - pending_cap).max(b.pos);
            let row_bytes = (HEAD_DIM as usize) * F32_BYTES;
            let half = (pending_cap as usize) * row_bytes;
            for p in first_c..prefix_capture.at {
                let dst = ((p % pending_cap) as usize) * row_bytes;
                let src = ((2 + p - b.pos) as usize) * row_bytes;
                ptr::copy_nonoverlapping(
                    CK.ptr.add(src),
                    prefix_capture.cstate[lu].add(dst),
                    row_bytes,
                );
                ptr::copy_nonoverlapping(
                    CS.ptr.add(src),
                    prefix_capture.cstate[lu].add(half + dst),
                    row_bytes,
                );
            }
        }
        prefix_capture.captured[lu] = 1;
    }
}

/// Finalizes an in-flight prefix snapshot, materializing DSpark draft rings when enabled.
unsafe fn prefix_complete(c: *mut GpuCommandBuffer) {
    // SAFETY: Single engine thread runs after all prefill chunks finish.
    unsafe {
        if prefix_capture.at < 0 {
            return;
        }
        for l in 0..LAYERS {
            if (prefix_capture.encoder_only == 0 || l <= ENCODER_LAST_LAYER)
                && prefix_capture.captured[l as usize] == 0
            {
                die_msg(&format!("prefix snapshot missed layer {l}"));
            }
        }
        if opt.draft != 0 && prefix_capture.encoder_only == 0 {
            let original_taps = MAINH;
            let mut original_rings = [EMPTY_BUF; DRAFTS as usize];
            MAINH = prefix_taps;
            for (d, orig_slot) in original_rings.iter_mut().enumerate() {
                let dp = draft_ptr(d as c_int);
                *orig_slot = (*dp).ring;
                (*dp).ring = *(&raw const prefix_drings).cast::<Buf>().add(d);
            }
            prompt_pass = 1;
            draft_keys(
                c,
                prefix_capture.at - prefix_capture.tap_first,
                prefix_capture.tap_first,
            );
            prompt_pass = 0;
            for (d, &orig) in original_rings.iter().enumerate() {
                let dp = draft_ptr(d as c_int);
                ptr::copy_nonoverlapping((*dp).ring.ptr, prefix_capture.dring[d], (*dp).ring.size);
                (*dp).ring = orig;
            }
            MAINH = original_taps;
        }
        forward_info.prefix_tokens = prefix_capture.at;
        forward_info.prefix_encoder_only = prefix_capture.encoder_only;
        prefix_capture.at = -1;
    }
}

/// Computes per-layer starting positions `replay_first` for an exact rolling-state replay at `k`.
unsafe fn replay_starts(k: c_int) {
    // SAFETY: Single engine thread writes per-pass `replay_first`.
    unsafe {
        let ring_cap = ring_rows();
        let mut s = k - ring_cap;
        let rf = (&raw mut replay_first).cast::<c_int>();
        for l in (0..LAYERS).rev() {
            if s > k - ring_cap {
                s = k - ring_cap;
            }
            if s < 0 {
                s = 0;
            }
            let y = layer_ptr(l);
            if (*y).kv_source != 0 && (*y).ratio == 2 {
                s &= !1;
            }
            *rf.add(l as usize) = s;
            s -= WINDOW - 1;
        }
    }
}

/// Returns the active rewind margin retained beyond [`WINDOW`] in every sliding-window ring.
///
/// # Safety
/// Reads global model options set by `deepseek_load`.
pub unsafe extern "C" fn deepseek_rewind_margin() -> c_int {
    // SAFETY: Single engine thread reads `opt`.
    unsafe { replay_margin() }
}

/// Returns the effective average row count replayed per layer when rebuilding rolling state at `k`.
///
/// # Safety
/// Reads global model options and layer metadata initialized by `deepseek_load`.
pub unsafe extern "C" fn deepseek_replay_rows(k: c_int) -> c_int {
    if k <= 0 {
        return 0;
    }
    // SAFETY: Single engine thread reads `opt` and writes `replay_first`.
    unsafe {
        let ring_cap = ring_rows();
        if ds_opt().ced != 0 {
            return k.min(ring_cap);
        }
        replay_starts(k);
        let rf = (&raw const replay_first).cast::<c_int>();
        let mut rows = 0i64;
        for l in 0..LAYERS as usize {
            rows += i64::from(k - *rf.add(l));
        }
        ((rows + i64::from(LAYERS) - 1) / i64::from(LAYERS)) as c_int
    }
}

/// Returns the earliest token position needed in layer 0 to replay rolling state up to `k`.
///
/// # Safety
/// Reads global model options and layer metadata initialized by `deepseek_load`.
pub unsafe extern "C" fn deepseek_replay_start(k: c_int) -> c_int {
    if k <= 0 {
        return 0;
    }
    // SAFETY: Single engine thread reads `opt` and writes `replay_first`.
    unsafe {
        let ring_cap = ring_rows();
        if ds_opt().ced != 0 {
            return (k - ring_cap).max(0);
        }
        replay_starts(k);
        *(&raw const replay_first).cast::<c_int>()
    }
}

/// Returns the chunk-relative first row executed by CED decoder layers (`> 20`).
#[inline]
unsafe fn decoder_begin(n: c_int, pos: c_int) -> c_int {
    // SAFETY: Single engine thread reads per-pass CED flags.
    unsafe {
        if ced_compact == 0 || ced_first <= pos as u32 {
            return 0;
        }
        let diff = ced_first - pos as u32;
        if diff < n as u32 { diff as c_int } else { n }
    }
}

/// Computes the causal prefill pruning plan for chunk `[pos, pos + count)` at decoder `layer`.
unsafe fn decoder_plan(pos: c_int, count: c_int, layer: c_int) -> PrefillPrune {
    // SAFETY: Single engine thread reads pruning and capture globals.
    unsafe {
        let remaining = (LAYERS - 1 - layer).max(0);
        prefill_prune_plan(PruneParams {
            start: pos,
            count,
            end: prefill_prune_end,
            prefix: prefix_capture.at,
            stages: remaining,
            window: WINDOW,
            rewind: replay_margin(),
            block: PRUNE_ROWS,
        })
    }
}

/// Runs one prompt chunk of `n` tokens from `pos0` layer by layer across all backbone layers.
///
/// Returns `true` on completion, or `false` if process shutdown stopped the chunk early.
unsafe fn prefill(
    c: *mut GpuCommandBuffer,
    tokens: *const c_int,
    n: c_int,
    pos0: c_int,
    wait: *const PassWait,
    mut pass_guard: Option<&mut MoePassGuard<'_, DeepSeekStore>>,
) -> bool {
    // SAFETY: Single engine thread runs layer-by-layer prompt execution and GPU sync.
    unsafe {
        if pos0 + n > opt.ctx {
            let ctx = opt.ctx;
            die_msg(&format!("context full ({ctx} tokens)"));
        }
        ced_active = c_int::from(ced_first != 0);
        prompt_pass = 1;
        let mut retained = n - decoder_begin(n, pos0);
        let mut plan = PrefillPrune {
            prefix_begin: 0,
            prefix_end: 0,
            tail_begin: 0,
            kept: n,
            suffix_rows: n,
        };
        if prefill_prune_active != 0 {
            plan = decoder_plan(pos0, n, DECODER_FIRST_LAYER);
            retained = decoder_plan(pos0, n, LAYERS - 1).suffix_rows;
        }
        forward_info.chunks += 1;
        forward_info.decoder_tokens += if prefill_prune_active != 0 {
            plan.kept
        } else {
            retained
        };
        let c0 = *expert_stats();
        prefill_n = n;
        prefill_layer = 0;
        let mut write_pos = pos0;
        if (bounded != 0 || replaying != 0) && write_pos < replay_keep as c_int {
            write_pos = replay_keep as c_int;
        }
        if pos0 + n > write_pos {
            state_prepare_write(active, write_pos, (pos0 + n + 1) - write_pos);
        }
        request_capacity(n);
        for i in 0..n as usize {
            *IMG.ptr.add(i) = u8::from(*tokens.add(i) < 0);
        }
        let rows_bytes = (n as usize) * size_of::<[[i64; ENGRAM_ROWS as usize]; 2]>();
        let rows = memory_host_alloc_required(work_slot, rows_bytes)
            .cast::<[[i64; ENGRAM_ROWS as usize]; 2]>();
        for i in 0..n as usize {
            engram_hash(*tokens.add(i), pos0 + i as c_int, rows.add(i));
            if prefix_capture.at == pos0 + i as c_int + 1 {
                ptr::copy_nonoverlapping(
                    history.cast::<u8>(),
                    prefix_capture.history,
                    HISTORY_LEN * size_of::<i32>(),
                );
            }
        }
        let mut rr = Rows {
            rows: rows.cast_const(),
            n,
            read: [ops::threads_group_new(), ops::threads_group_new()],
            owner: ptr::null_mut(),
            reserved: 0,
            codes: [ptr::null_mut(); 2],
            scales: [ptr::null_mut(); 2],
        };
        rows_begin(&raw mut rr);
        for grp in rr.read {
            ops::threads_group_enter(grp);
        }
        ops::threads_async(
            ptr::null_mut(),
            ThreadsPriority::Initiated,
            (&raw mut rr).cast::<c_void>(),
            read_rows,
        );
        if n >= EMBED_PREFETCH_MIN_ROWS && ds_opt().substitute <= 0.0 {
            let mut all = [0 as c_int; EXPERTS as usize];
            for (e, slot) in all.iter_mut().enumerate() {
                *slot = e as c_int;
            }
            ops::expert_store_read_ahead(experts_store, 0, all.as_ptr(), EXPERTS, 2 * EXPERTS);
        }
        let mut s = 0 as c_int;
        while s < n {
            let batch_n = (n - s).min(MB);
            embed_rows(c, tokens.add(s as usize), batch_n, s, pos0 + s, s + MB < n);
            s += MB;
        }
        let mut stopped = false;
        let rf = (&raw const replay_first).cast::<c_int>();
        for l in 0..LAYERS {
            if stopped {
                break;
            }
            if prefill_prune_active != 0 && l > ENCODER_LAST_LAYER {
                plan = decoder_plan(pos0, n, l);
            }
            ops::expert_store_set_prompt_layer(experts_store, l);
            if l == ENGRAM_FIRST_LAYER || l == ENGRAM_SECOND_LAYER {
                pass_wait_group(rr.read[usize::from(l == ENGRAM_SECOND_LAYER)]);
            }
            let mut begin = 0 as c_int;
            let mut next = PrefillPrune {
                kept: n,
                suffix_rows: n,
                ..PrefillPrune::default()
            };
            if ced_compact != 0 {
                let first = decoder_begin(n, pos0);
                if first != 0 && !all_logits.is_null() {
                    die_msg("compact prefill cannot return logits for discarded rows");
                }
                if l > ENCODER_LAST_LAYER {
                    begin = first;
                }
                if l + 1 > ENCODER_LAST_LAYER {
                    next.tail_begin = first;
                    next.kept = n - first;
                    next.suffix_rows = next.kept;
                }
            } else if prefill_prune_active != 0 && l + 1 > ENCODER_LAST_LAYER && l + 1 < LAYERS {
                next = decoder_plan(pos0, n, l + 1);
            }
            let next_first = if l + 1 == LAYERS {
                n
            } else if replaying != 0 {
                *rf.add((l + 1) as usize) - pos0
            } else {
                0
            };
            if replaying != 0 {
                let rel = *rf.add(l as usize) - pos0;
                if rel > begin {
                    begin = rel.min(n);
                }
            }
            let mut first_batch = true;
            let mut row_s = begin;
            while row_s < n {
                if is_shutdown_requested() {
                    stopped = true;
                    break;
                }
                let mut end = n;
                if prefill_prune_active != 0 && l > ENCODER_LAST_LAYER {
                    if row_s < plan.prefix_begin {
                        row_s = plan.prefix_begin;
                    }
                    if row_s >= plan.prefix_end && row_s < plan.tail_begin {
                        row_s = plan.tail_begin;
                    }
                    if row_s >= n {
                        break;
                    }
                    if row_s < plan.prefix_end {
                        end = plan.prefix_end;
                    }
                }
                let batch_rows = (end - row_s).min(MB);
                let b = Batch {
                    m: batch_rows,
                    pos: pos0 + row_s,
                    row: row_s,
                };
                if l > ENCODER_LAST_LAYER {
                    forward_info.decoder_row_layers += b.m;
                }
                prefix_before(&b, l);
                *c = begin_ds_cmd(b.m);
                if l == ENGRAM_FIRST_LAYER || l == ENGRAM_SECOND_LAYER {
                    engram(c, &b, l);
                }
                capture(c, &b, l, n, retained.min(WINDOW));
                prefix_inputs(c, &b, l);
                attention(c, &b, l);
                let approx = ds_opt().substitute > 0.0;
                let batch = row_s..row_s + batch_rows;
                let live = if prefill_prune_active != 0 {
                    next.output_rows(batch, next_first, (l == LAYERS - 1).then_some(n - 1))
                } else {
                    batch
                };
                let skip = live.start - row_s;
                let ffn = Batch {
                    m: live.end - live.start,
                    row: live.start,
                    pos: pos0 + live.start,
                };
                // The last layer routes only the row that produces the next token.
                let predict_from = if prefill_prune_active != 0 && l + 2 == LAYERS {
                    next_first.max(n - 1)
                } else {
                    next_first
                };
                let ahead = PromptAhead::new(next, live, predict_from, approx);
                if ffn.m > 0 {
                    ffn_front(c, &ffn, l, Some(&ahead), skip);
                }
                let overlap_shared = ffn.m > 0 && wait.is_null() && other_passes == 0;
                let sig = if overlap_shared {
                    ops::gpu_signal(c, event)
                } else {
                    0
                };
                if ffn.m > 0 {
                    shared_expert(c, ffn.m, layer_ptr(l), Some(l));
                }
                model_commit(c);
                if first_batch {
                    expert_store_resize_in_prompt(experts_store, l);
                }
                first_batch = false;
                if overlap_shared {
                    model_wait_signal(sig);
                } else {
                    model_sync();
                }
                held_release();
                prefix_after(&b, l);
                // Start the prompt's reads before yielding to the decoder only
                // when every pass has room to hold and stage a full layer.
                let overlap_reads = !wait.is_null()
                    && other_passes > 0
                    && !approx
                    && ffn.m * TOPK >= EXPERTS
                    && ops::expert_store_slot_count(experts_store)
                        >= (other_passes + 1).saturating_mul(2 * EXPERTS);
                if !wait.is_null() && !overlap_reads {
                    pass_wait(wait);
                }
                if ffn.m > 0 {
                    let later = if overlap_reads { wait } else { ptr::null() };
                    routed_batch(c, &ffn, l, &ahead, skip, later, approx);
                    model_commit(c);
                }
                row_s += batch_rows;
            }
            if stopped {
                break;
            }
            if opt.quiet == 0 {
                eprint!("\rprefill: layer {}/{}", l + 1, LAYERS);
            }
            prefill_layer = l + 1;
        }
        ops::expert_store_set_prompt_layer(experts_store, -1);
        prompt_pass = 0;
        if opt.quiet == 0 {
            eprint!("\r                         \r");
        }
        if retained != 0 && !stopped {
            *c = ops::gpu_begin(gpu);
            let last = (n - 1) as usize;
            hc_pre_norm(
                c,
                1,
                &raw const HS,
                last * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize),
                &raw const MF,
                last * (MIX as usize) * F32_BYTES,
                &raw const final_norm,
            );
            head_out(c, 1, &raw const logits);
            model_commit(c);
        }
        model_sync();
        held_release();
        if !all_logits.is_null() && !stopped {
            for r in 0..n as usize {
                *c = ops::gpu_begin(gpu);
                hc_pre_norm(
                    c,
                    1,
                    &raw const HS,
                    r * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize),
                    &raw const MF,
                    r * (MIX as usize) * F32_BYTES,
                    &raw const final_norm,
                );
                head_out(c, 1, &raw const logits);
                model_commit(c);
                model_sync();
                ptr::copy_nonoverlapping(
                    logits.ptr.cast::<f32>(),
                    all_logits.add(r * (VOCAB as usize)),
                    VOCAB as usize,
                );
            }
            ptr::copy_nonoverlapping(
                all_logits.add(((n - 1) as usize) * (VOCAB as usize)),
                logits.ptr.cast::<f32>(),
                VOCAB as usize,
            );
        }
        for grp in rr.read {
            pass_wait_group(grp);
            ops::threads_group_free(grp);
        }
        rows_end(&raw mut rr);
        memory_host_free(work_slot, rows.cast::<c_void>());
        ptr::write_bytes(IMG.ptr, 0, n as usize);
        if opt.draft != 0 && retained != 0 && !stopped {
            let keep = retained.min(WINDOW);
            prompt_pass = 1;
            draft_keys(c, keep, pos0 + n - keep);
            prompt_pass = 0;
        }
        age_pass(&mut pass_guard);
        stats_add(&raw mut prefill_stats, &c0);
        prefill_rows += n as u64;
        prefill_layer = 0;
        prefill_n = 0;
        ced_active = 0;
        !stopped
    }
}

/// Runs a forward pass of `args.n` tokens from `args.pos`, chunking prompts to fit memory.
unsafe fn forward(c: *mut GpuCommandBuffer, args: ForwardArgs) -> *const f32 {
    // SAFETY: Caller validates `tokens` covers `n` elements and `prefix_dst` fits `saved_bytes()`.
    unsafe {
        if args.n < 1 || args.pos < 0 || args.n > opt.ctx - args.pos {
            die_msg("invalid forward range");
        }
        if args.prefix_pos >= 0
            && (args.prefix_pos <= args.pos || args.prefix_pos >= args.pos + args.n)
        {
            die_msg("invalid prefix snapshot position");
        }
        let dopt = ds_opt();
        ced_first = 0;
        ced_compact = 0;
        ced_active = 0;
        if dopt.ced != 0 && args.n > dopt.ced + replay_margin() {
            ced_first = (args.pos + args.n - (dopt.ced + replay_margin())) as u32;
            ced_compact = 1;
        }
        prefill_prune_active = c_int::from(
            dopt.prefill_prune != 0
                && ced_first == 0
                && dopt.ced == 0
                && all_logits.is_null()
                && dopt.substitute <= 0.0
                && opt.dump_fd < 0
                && opt.routes_fd < 0,
        );
        prefill_prune_end = args.pos + args.n;
        forward_info = DeepSeekForwardInfo {
            tokens: args.n,
            ced_tokens: dopt.ced,
            ced_applied: c_int::from(ced_compact != 0 && ced_first > args.pos as u32),
            ..DeepSeekForwardInfo::zeroed()
        };
        prefix_prepare(args.prefix_pos, args.pos, args.prefix_dst);
        let mut done = 0 as c_int;
        while done < args.n {
            let want = if opt.dump_fd >= 0 {
                1
            } else {
                (args.n - done).min(prefill_chunk)
            };
            let Some(em) = live_engine_model_mut() else {
                return ptr::null();
            };
            let Some(mut admission) = MemoryAccountAdmission::new((*work_slot).account) else {
                return ptr::null();
            };
            let want_rows = PassRows::new(want as usize).expect("non-zero forward chunk");
            let Ok(mut pass_guard) =
                em.prepare_moe_pass(&mut admission, want_rows, args.prompt || args.n > 1)
            else {
                return ptr::null();
            };
            let k = pass_guard.rows().get() as c_int;
            if (k > 1 || args.prompt) && opt.dump_fd < 0 {
                let every = all_logits;
                if !every.is_null() {
                    all_logits = every.add((done as usize) * (VOCAB as usize));
                }
                let completed = prefill(
                    c,
                    args.tokens.add(done as usize),
                    k,
                    args.pos + done,
                    args.wait,
                    Some(&mut pass_guard),
                );
                all_logits = every;
                drop(pass_guard);
                if !completed {
                    prefix_capture.at = -1;
                    prefill_prune_active = 0;
                    return ptr::null();
                }
            } else {
                step(
                    c,
                    args.tokens.add(done as usize),
                    1,
                    args.pos + done,
                    Some(&mut pass_guard),
                );
                drop(pass_guard);
                forward_info.chunks += 1;
                forward_info.decoder_tokens += 1;
                forward_info.decoder_row_layers += LAYERS - DECODER_FIRST_LAYER;
            }
            done += k;
            if opt.dump_fd < 0 {
                stream_prefill_chunk_done(args.wait, args.pos + done);
            }
        }
        prefix_complete(c);
        forward_info.prune_applied = c_int::from(
            prefill_prune_active != 0 && forward_info.decoder_tokens < forward_info.tokens,
        );
        prefill_prune_active = 0;
        if opt.dump_fd >= 0 {
            write_fd_or_die(
                opt.dump_fd,
                logits.ptr.cast::<c_void>(),
                (VOCAB as usize) * F32_BYTES,
                "dump failed",
            );
        }
        logits.ptr.cast::<f32>()
    }
}

/// Runs `n` tokens from `pos` through the loaded DeepSeek model and returns final logits.
///
/// # Safety
/// `deepseek_load` must have succeeded and `tokens` must point to `n` readable token IDs.
pub unsafe extern "C" fn deepseek_forward(
    tokens: *const c_int,
    n: c_int,
    pos: c_int,
) -> *const f32 {
    let mut cmd = empty_cmd();
    // SAFETY: Caller supplies a loaded model and `n` readable token IDs.
    unsafe {
        forward(
            &raw mut cmd,
            ForwardArgs {
                tokens,
                n,
                pos,
                prefix_pos: -1,
                prefix_dst: ptr::null_mut(),
                prompt: false,
                wait: ptr::null(),
            },
        )
    }
}

/// Prefills `tokens[from..n]`, optionally replaying rolling state and capturing a prefix snapshot.
///
/// # Safety
/// `tokens` must point to `n` readable token IDs. When `capture >= 0`, `captured` must be
/// non-null and writable. `wait`, when non-null, must remain valid for the duration of the call.
pub unsafe extern "C" fn deepseek_prefill(
    tokens: *const c_int,
    n: c_int,
    from: c_int,
    mut replay: c_int,
    capture_pos: c_int,
    captured: *mut *mut Snapshot,
    wait: *const PassWait,
) -> *const f32 {
    let mut cmd = empty_cmd();
    // SAFETY: Single engine thread validates bounds and manages replay/capture state.
    unsafe {
        prediction::break_sequence();
        if from < 0 || from >= n || n > opt.ctx {
            die_msg(&format!("invalid prefill of positions {from} to {n}"));
        }
        if from == 0 {
            replay = 0;
        }
        let mut start = from;
        if replay != 0 && ds_opt().ced != 0 {
            start = deepseek_replay_start(from);
            bounded = 1;
            bounded_first = start as u32;
            replay_keep = from as u32;
        } else if replay != 0 {
            replay_starts(from);
            start = *(&raw const replay_first).cast::<c_int>();
            replaying = 1;
            replay_keep = from as u32;
        }
        if capture_pos >= 0 && (capture_pos <= start || capture_pos >= n || captured.is_null()) {
            die_msg(&format!(
                "invalid capture at {capture_pos} in a prefill of positions {start} to {n}"
            ));
        }
        let mut snap: *mut Snapshot = ptr::null_mut();
        if capture_pos >= 0 {
            snap = ops::xmalloc(size_of::<Snapshot>()).cast::<Snapshot>();
            *snap = Snapshot {
                pos: capture_pos,
                extent: LAYERS - 1,
                rows: memory_host_alloc_required(&raw mut state_slot, saved_bytes()).cast::<u8>(),
                logits: ptr::null_mut(),
            };
        }
        deepseek_continue_at(tokens, start);
        let lg = forward(
            &raw mut cmd,
            ForwardArgs {
                tokens: tokens.add(start as usize),
                n: n - start,
                pos: start,
                prefix_pos: capture_pos,
                prefix_dst: if snap.is_null() {
                    ptr::null_mut()
                } else {
                    (*snap).rows
                },
                prompt: true,
                wait,
            },
        );
        replaying = 0;
        bounded = 0;
        if !snap.is_null() && lg.is_null() {
            deepseek_snapshot_free(snap);
            snap = ptr::null_mut();
        }
        if !snap.is_null() {
            if forward_info.prefix_encoder_only != 0 {
                (*snap).extent = ENCODER_LAST_LAYER;
            }
            *captured = snap;
        }
        lg
    }
}

/// Returns the plan summary recorded by the most recent forward or prefill call.
///
/// # Safety
/// Reads the per-pass `forward_info` global on the engine thread.
pub unsafe extern "C" fn deepseek_last_forward_info() -> DeepSeekForwardInfo {
    // SAFETY: Single engine thread owns `forward_info`.
    unsafe { forward_info }
}

/// Decodes one token for each of `m` sequence states in a single batched pass.
///
/// # Safety
/// `st`, `tokens`, and `pos` must each point to `m` valid entries with `1 <= m <= BATCH_ROWS`,
/// and `active` must point to a live [`State`].
pub unsafe extern "C" fn deepseek_decode_rows(
    st: *mut *mut State,
    tokens: *const c_int,
    pos: *const c_int,
    m: c_int,
) -> *const f32 {
    let mut cmd = empty_cmd();
    // SAFETY: Single engine thread sets per-pass `row_state`, `row_pos`, and `nrows`.
    unsafe {
        if !(1..=BATCH_ROWS).contains(&m) {
            die_msg(&format!("{m} rows of sequences at once: 1 to {BATCH_ROWS}"));
        }
        let Some(em) = live_engine_model_mut() else {
            return ptr::null();
        };
        let Some(mut admission) = MemoryAccountAdmission::new((*work_slot).account) else {
            return ptr::null();
        };
        let req_rows = PassRows::new(m as usize).expect("non-zero decode batch");
        let Ok(mut pass_guard) = em.prepare_moe_pass(&mut admission, req_rows, false) else {
            return ptr::null();
        };
        let states_dst = (&raw mut row_state).cast::<*mut State>();
        let pos_dst = (&raw mut row_pos).cast::<c_int>();
        for r in 0..m as usize {
            let pr = *pos.add(r);
            let sr = *st.add(r);
            if pr >= opt.ctx {
                let ctx = opt.ctx;
                die_msg(&format!("context full ({ctx} tokens)"));
            }
            state_prepare_write(sr, pr, 2);
            *states_dst.add(r) = sr;
            *pos_dst.add(r) = pr;
        }
        nrows = m;
        step(&raw mut cmd, tokens, m, *pos, Some(&mut pass_guard));
        drop(pass_guard);
        nrows = 0;
        history = (*active).history.as_mut_ptr();
        logits.ptr.cast::<f32>()
    }
}

/// Encodes full block keys and values, then computes only the requested output rows.
///
/// # Safety
/// The engine owns the draft buffers and the open command buffer. The stage index
/// must be valid and the requested prefix must contain one to `BLOCK` rows.
unsafe fn draft_stage(c: *mut GpuCommandBuffer, d: c_int, pos: c_int, outputs: c_int) {
    // SAFETY: Single engine thread encodes onto active command buffer `c`.
    unsafe {
        let m = BLOCK;
        let y = draft_ptr(d);
        hc_mix(
            c,
            HcMixArgs {
                m: BLOCK,
                h: &raw const DHS,
                h_off: 0,
                y,
                ffn: false,
                mix: &raw const MA,
                mix_off: 0,
                pre: &raw const DMF,
                pre_off: 0,
                xp: ptr::null(),
            },
        );
        let qkv_prods = [
            Prod {
                w: &raw const (*y).wq_a,
                out: &raw const QA,
                off: 0,
                ldy: QRANK as u32,
            },
            Prod {
                w: &raw const (*y).wkv,
                out: &raw const KV,
                off: 0,
                ldy: HEAD_DIM as u32,
            },
        ];
        products(c, &qkv_prods, m, &raw const XQ, 0, DIM as u32, 1);

        // The final queries still attend to the entire block via the KV window.
        // No later stage consumes query or expert outputs beyond this prefix.
        let m = outputs;
        let n = QRANK as u32;
        ops::gpu_select_kernel(c, K_rmsnorm);
        ops::gpu_bind_buffer(c, 0, &raw const QA, 0);
        ops::gpu_bind_buffer(c, 1, &raw const (*y).q_norm, 0);
        ops::gpu_bind_buffer(c, 2, &raw const QR, 0);
        ops::gpu_bind_buffer(c, 3, &raw const QRQ, 0);
        ops::gpu_copy_bytes(c, 4, (&raw const n).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(c, [m as u32, 1, 1], [1024, 1, 1]);

        linear(
            c,
            LinearArgs {
                w: &raw const (*y).wq_b,
                m,
                input: &raw const QRQ,
                in_off: 0,
                lda: QRANK as u32,
                out: &raw const Q,
                out_off: 0,
                ldy: (HEADS * HEAD_DIM) as u32,
                round: 1,
            },
        );
        let p32 = pos as u32;
        let bw = Win {
            pos: p32,
            base: p32,
            modulus: LINEAR_MOD,
        };
        ops::gpu_select_kernel(c, K_kv_window);
        ops::gpu_bind_buffer(c, 0, &raw const KV, 0);
        ops::gpu_bind_buffer(c, 1, &raw const (*y).kv_norm, 0);
        ops::gpu_bind_buffer(c, 2, &raw const cs_base, 0);
        ops::gpu_bind_buffer(c, 3, &raw const BLK, 0);
        ops::gpu_copy_bytes(c, 4, (&raw const bw).cast::<c_void>(), size_of::<Win>());
        ops::gpu_run_kernel(c, [BLOCK as u32, 1, 1], [512, 1, 1]);

        let at = Att {
            win: Win {
                pos: p32.wrapping_sub(1),
                base: 0,
                modulus: WINDOW as u32,
            },
            first: 0,
            comp_rows: 1,
            packed: 0,
            slice_off: 0,
            page_shift: 0,
            pad: 0,
        };
        let slot = LAYERS + d;
        let tgt = ATGT
            .ptr
            .cast::<AttTarget>()
            .add((slot as usize) * (FEW as usize));
        for r in 0..m as usize {
            let qr = r * (HEADS as usize) * (HEAD_DIM as usize) * F32_BYTES;
            *tgt.add(r) = AttTarget {
                q: Q.address + qr as u64,
                ring: (*y).ring.address,
                comp: BLK.address,
                sel: DSEL.address,
                cs: cs_base.address + ((r + 1) * DRAFT_CS_ROW_BYTES) as u64,
                o: O.address + qr as u64,
                at,
            };
        }
        attend_batch(c, slot, m, &raw const (*y).sink);
        ops::gpu_select_kernel(c, K_attn_out);
        ops::gpu_bind_buffer(c, 0, &raw const O, 0);
        ops::gpu_bind_buffer(c, 1, &raw const cs_base, 0);
        ops::gpu_bind_buffer(c, 2, &raw const O, 0);
        ops::gpu_copy_bytes(c, 3, (&raw const p32).cast::<c_void>(), size_of::<u32>());
        ops::gpu_run_kernel(
            c,
            [((m * HEADS * HEAD_DIM) as u32) / VEC_ELEMS_PER_TG, 1, 1],
            [256, 1, 1],
        );

        linear(
            c,
            LinearArgs {
                w: &raw const (*y).wo_a,
                m,
                input: &raw const O,
                in_off: 0,
                lda: (HEADS * HEAD_DIM) as u32,
                out: &raw const OA,
                out_off: 0,
                ldy: (OGROUPS * ORANK) as u32,
                round: 1,
            },
        );
        quant(
            c,
            &raw const OA,
            &raw const OA,
            (m as usize) * (OGROUPS as usize) * (ORANK as usize),
        );
        linear_hc_post(
            c,
            LinearHcPostArgs {
                w: &raw const (*y).wo_b,
                m,
                input: &raw const OA,
                in_off: 0,
                lda: (OGROUPS * ORANK) as u32,
                mix: &raw const MA,
                res: &raw const DHS,
                res_off: 0,
                out: &raw const H1,
            },
        );
        hc_mix(
            c,
            HcMixArgs {
                m,
                h: &raw const H1,
                h_off: 0,
                y,
                ffn: true,
                mix: &raw const DMF,
                mix_off: 0,
                pre: &raw const MA,
                pre_off: 0,
                xp: ptr::null(),
            },
        );
        linear(
            c,
            LinearArgs {
                w: &raw const (*y).gate,
                m,
                input: &raw const X,
                in_off: 0,
                lda: DIM as u32,
                out: &raw const GL,
                out_off: 0,
                ldy: DRAFT_EXPERTS as u32,
                round: 0,
            },
        );
        let dr = [Routing {
            lg: &raw const GL,
            lg_off: 0,
            y,
            out: &raw const RT,
            off: 0,
            k: DRAFT_TOPK as u32,
            stride: RT_ROW_INTS as u32,
            weighted: 1,
        }];
        route_top(c, m, &dr, 0);
        let eo = ((2 * LAYERS + d) as usize) * ETAB_STRIDE;
        let cache_layer = LAYERS + d;
        let mut stage_gen = 0u64;
        let resident = ds_opt().substitute <= 0.0
            && ops::expert_store_layer_is_reachable(experts_store, cache_layer, &raw mut stage_gen)
                != 0;
        // When the router must return to the host, let it schedule the missing
        // weights while the GPU evaluates the shared expert.
        let routed = (!resident).then(|| ops::gpu_signal(c, event));
        shared_expert(c, m, y, None);
        if resident {
            refresh_layer_addrs(cache_layer, stage_gen);
            hold_layer_if_needed(cache_layer);
            let addr_off =
                (cache_layer as usize) * (EXPERTS as usize) * size_of::<LayerExpertAddr>();
            let ind_off = (cache_layer as usize) * INDIRECT_WORDS_PER_LAYER * size_of::<u32>();
            let topk = DRAFT_TOPK as u32;
            let rp = ResolveParams {
                m: m as u32,
                topk,
                num_experts: DRAFT_EXPERTS as u32,
                up_x: (INTER as u32) / 32,
                down_x: (DIM as u32) / 32,
                copy_rt: 0,
                grp_div: 1,
            };
            ops::gpu_select_kernel(c, K_resolve_expert_groups);
            ops::gpu_bind_buffer(c, 0, &raw const RT, 0);
            ops::gpu_bind_buffer(c, 1, &raw const LAYER_ADDRS, addr_off);
            ops::gpu_bind_buffer(c, 2, &raw const ETAB, eo);
            ops::gpu_bind_buffer(c, 3, &raw const INDIRECT, ind_off);
            ops::gpu_bind_buffer(c, 4, &raw const FAST_RT, 0);
            ops::gpu_copy_bytes(
                c,
                5,
                (&raw const rp).cast::<c_void>(),
                size_of::<ResolveParams>(),
            );
            ops::gpu_run_kernel(c, [1, 1, 1], [32, 1, 1]);

            read_scales(c, cache_layer);
            ops::gpu_select_kernel(c, K_moe_up_g);
            ops::gpu_bind_buffer(c, 0, &raw const ETAB, eo);
            ops::gpu_bind_buffer(c, 1, &raw const XQ, 0);
            ops::gpu_bind_buffer(c, 2, &raw const MH, 0);
            ops::gpu_copy_bytes(c, 3, (&raw const topk).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel_indirect(c, &raw const INDIRECT, ind_off, [256, 1, 1]);

            ops::gpu_select_kernel(c, K_moe_down_g);
            ops::gpu_bind_buffer(c, 0, &raw const ETAB, eo);
            ops::gpu_bind_buffer(c, 1, &raw const MH, 0);
            ops::gpu_bind_buffer(c, 2, &raw const PARTS, 0);
            ops::gpu_copy_bytes(c, 3, (&raw const topk).cast::<c_void>(), size_of::<u32>());
            ops::gpu_run_kernel_indirect(
                c,
                &raw const INDIRECT,
                ind_off + 3 * size_of::<u32>(),
                [256, 1, 1],
            );
            experts_sum_m(c, m, 0, 0, topk, &raw const DMF, &raw const DHS);
            return;
        }
        model_commit(c);
        model_wait_signal(routed.expect("host-routed stage has a completion signal"));
        let mut need = [0 as c_int; (BLOCK * DRAFT_TOPK) as usize];
        let mut nn = 0usize;
        let rt = RT.ptr.cast::<c_int>();
        let rw = RT.ptr.cast::<f32>();
        let approx = ds_opt().substitute > 0.0;
        for r in 0..m as usize {
            if approx {
                let replaced = substitute(SubstituteArgs {
                    cl: cache_layer,
                    y,
                    z: GL.ptr.cast::<f32>().add(r * (DRAFT_EXPERTS as usize)),
                    n: DRAFT_EXPERTS,
                    idx: rt.add(r * RT_ROW_INTS),
                    wts: rw.add(r * RT_ROW_INTS + RT_WEIGHT_OFFSET),
                    k: DRAFT_TOPK,
                    read: None,
                    vl: 0,
                });
                (*expert_stats()).substituted += replaced as u64;
            }
            for k in 0..DRAFT_TOPK as usize {
                let e = *rt.add(r * RT_ROW_INTS + k);
                if !need[..nn].contains(&e) {
                    need[nn] = e;
                    nn += 1;
                }
            }
        }
        hold_layer_if_needed(cache_layer);
        if need[..nn]
            .iter()
            .any(|&e| ops::expert_store_is_ready(experts_store, cache_layer, e) == 0)
        {
            expert_store_read_and_wait(experts_store, cache_layer, need.as_ptr(), nn as c_int);
        }
        *c = ops::gpu_begin(gpu);
        let ng = build_expert_groups(
            c,
            ExpertGroupArgs {
                l: cache_layer,
                eo,
                m,
                topk: DRAFT_TOPK,
                rt,
                rw,
                ready: None,
                want: 0,
            },
        );
        experts_go_grouped(c, cache_layer, eo, ng, DRAFT_TOPK as u32);
        experts_sum_m(
            c,
            m,
            0,
            0,
            DRAFT_TOPK as u32,
            &raw const DMF,
            &raw const DHS,
        );
    }
}

/// Proposes `n` (`1..=BLOCK`) DSpark speculative draft tokens after `token` at `pos`.
///
/// # Safety
/// The model must be loaded with draft support enabled and `drafts` must point to `n`
/// writable `c_int` elements.
pub unsafe extern "C" fn deepseek_propose_drafts(
    token: c_int,
    pos: c_int,
    drafts: *mut c_int,
    n: c_int,
) {
    // SAFETY: Single engine thread owns draft staging buffers and GPU submission.
    unsafe {
        if token < 0 {
            die_msg(&format!("a draft after an image's token (position {pos})"));
        }
        if !(1..=BLOCK).contains(&n) {
            die_msg(&format!(
                "deepseek_propose_drafts needs 1 to {BLOCK} draft rows"
            ));
        }
        work_capacity(BLOCK);
        let t0 = monotonic_seconds();
        let t = i64::from(token);
        ops::io_read_rows(
            embed_t.fd,
            embed_t.off,
            (DIM * 2) as u32,
            &raw const t,
            1,
            DEROW.ptr,
        );
        for r in 0..BLOCK as usize {
            let pre = DMF.ptr.cast::<f32>().add(r * (MIX as usize));
            *pre = 1.0;
            *pre.add(1) = 0.0;
            *pre.add(2) = 0.0;
            *pre.add(3) = 0.0;
        }
        *DTOK.ptr.cast::<c_int>() = token;
        let mut cmd = ops::gpu_begin(gpu);
        ops::gpu_select_kernel(&raw mut cmd, K_embed);
        ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const DEROW, 0);
        ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const DHS, 0);
        ops::gpu_run_kernel(
            &raw mut cmd,
            [(DIM as u32) / VEC_ELEMS_PER_TG, BLOCK as u32, 1],
            [256, 1, 1],
        );
        for d in 0..DRAFTS {
            let outputs = if d + 1 == DRAFTS && ds_opt().substitute <= 0.0 {
                n
            } else {
                BLOCK
            };
            draft_stage(&raw mut cmd, d, pos, outputs);
        }
        hc_pre_norm(
            &raw mut cmd,
            n,
            &raw const DHS,
            0,
            &raw const DMF,
            0,
            &raw const draft_norm,
        );
        head_out(&raw mut cmd, n, &raw const DLOG);
        let v = VOCAB as u32;
        for r in 0..n as usize {
            ops::gpu_select_kernel(&raw mut cmd, K_markov);
            ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const markov_embed, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const markov_head, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 2, &raw const DTOK, r * size_of::<c_int>());
            ops::gpu_bind_buffer(
                &raw mut cmd,
                3,
                &raw const DLOG,
                r * (VOCAB as usize) * F32_BYTES,
            );
            ops::gpu_run_kernel(&raw mut cmd, [(VOCAB as u32) / 8, 1, 1], [256, 1, 1]);

            ops::gpu_select_kernel(&raw mut cmd, K_argmax);
            ops::gpu_bind_buffer(
                &raw mut cmd,
                0,
                &raw const DLOG,
                r * (VOCAB as usize) * F32_BYTES,
            );
            ops::gpu_bind_buffer(
                &raw mut cmd,
                1,
                &raw const DTOK,
                (r + 1) * size_of::<c_int>(),
            );
            ops::gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const v).cast::<c_void>(),
                size_of::<u32>(),
            );
            ops::gpu_run_kernel(&raw mut cmd, [1, 1, 1], [1024, 1, 1]);
        }
        // Keep scores with this pass's token IDs across cooperative GPU waits.
        if !super::state::confidence_head.obj.is_null() {
            ops::gpu_select_kernel(&raw mut cmd, super::state::K_dspark_confidence);
            ops::gpu_bind_buffer(&raw mut cmd, 0, &raw const DHS, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 1, &raw const DMF, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 2, &raw const markov_embed, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 3, &raw const DTOK, 0);
            ops::gpu_bind_buffer(&raw mut cmd, 4, &raw const super::state::confidence_head, 0);
            ops::gpu_bind_buffer(
                &raw mut cmd,
                5,
                &raw const DTOK,
                super::types::DRAFT_IDS * size_of::<c_int>(),
            );
            ops::gpu_run_kernel(
                &raw mut cmd,
                [n as u32, 1, 1],
                [super::types::MARKOV_RANK as u32, 1, 1],
            );
        }
        model_commit(&raw mut cmd);
        model_sync();
        held_release();
        ptr::copy_nonoverlapping(DTOK.ptr.cast::<c_int>().add(1), drafts, n as usize);
        *(&raw mut phase_s).cast::<f64>().add(6) += monotonic_seconds() - t0;
    }
}

/// Stops before a draft that disagrees with the copied draw or risks too much read time.
///
/// # Safety
/// This pass owns the synchronized DSpark IDs and logit rows until target verification.
pub(crate) unsafe fn preview_prefix(
    n: c_int,
    draws: crate::engine::sampling::DraftPreview,
) -> c_int {
    assert!((1..=BLOCK).contains(&n));
    // SAFETY: The draft block covers all n proposals. Both buffers belong to this pass.
    unsafe {
        let ids = DTOK;
        let values = DLOG;
        let tokens = &ids.as_slice::<c_int>()[1..=n as usize];
        let rows = &values.as_slice::<f32>()[..n as usize * VOCAB as usize];
        // Price an extra row by the fraction of target time spent waiting for expert reads.
        let wait_fraction = if decode_s > 0.0 {
            (decode_stats.read_s / decode_s).clamp(0.0, 1.0)
        } else {
            0.0
        };
        draws.prefix(rows, tokens, wait_fraction) as c_int
    }
}

/// Returns the most productive prefix of this pass's proposed tokens.
///
/// # Safety
/// The same active pass just proposed `n` drafts and synchronized its output.
pub(crate) unsafe fn draft_prefix(
    n: c_int,
    choice: &crate::engine::draft_choice::DraftChoice,
) -> c_int {
    // SAFETY: Confidence logits follow the token IDs in this pass's DTOK allocation.
    unsafe {
        if super::state::confidence_head.obj.is_null() {
            return n;
        }
        let start = super::types::DRAFT_IDS;
        let buffer = DTOK;
        let scores = &buffer.as_slice::<f32>()[start..start + n as usize];
        let stats = decode_stats;
        let extra = prediction::verification_seconds(&stats);
        choice.prefix_for_transfers(scores, &extra[..n as usize])
    }
}

/// Runs target verification for `m` tokens (base token followed by drafts) starting at `pos`.
///
/// Saves pre-verification Engram history so [`deepseek_accept`] can commit only accepted rows.
///
/// # Safety
/// `tokens` must point to `m` readable token IDs with `1 <= m <= min(replay_margin() + 1, FEW)`.
pub unsafe extern "C" fn deepseek_verify(tokens: *const c_int, m: c_int, pos: c_int) -> *const f32 {
    let mut cmd = empty_cmd();
    // SAFETY: Single engine thread saves `history` and executes `step` with `verifying = 1`.
    unsafe {
        if m < 1 || m > replay_margin() + 1 || m > FEW {
            die_msg("invalid target verification row count");
        }
        let Some(em) = live_engine_model_mut() else {
            return ptr::null();
        };
        let Some(mut admission) = MemoryAccountAdmission::new((*work_slot).account) else {
            return ptr::null();
        };
        let req_rows = PassRows::new(m as usize).expect("non-zero verify batch");
        let Ok(mut pass_guard) = em.prepare_moe_pass(&mut admission, req_rows, false) else {
            return ptr::null();
        };
        ptr::copy_nonoverlapping(
            history,
            (&raw mut verify_history).cast::<i32>(),
            HISTORY_LEN,
        );
        verifying = 1;
        step(&raw mut cmd, tokens, m, pos, Some(&mut pass_guard));
        drop(pass_guard);
        verifying = 0;
        logits.ptr.cast::<f32>()
    }
}

/// Copies only the accepted keys, splitting once if the sliding window wraps.
fn commit_draft_keys(window: &mut [u8], staged: &[u8], pos: usize, rows: usize) {
    let start = pos % WINDOW as usize;
    let first = rows.min(WINDOW as usize - start) * DRAFT_KEY_BYTES;
    let offset = start * DRAFT_KEY_BYTES;
    window[offset..offset + first].copy_from_slice(&staged[..first]);
    let total = rows * DRAFT_KEY_BYTES;
    window[..total - first].copy_from_slice(&staged[first..total]);
}

/// A rejected row must leave the previous key in its ring position, even after a wrap.
#[cfg(test)]
#[test]
fn staged_draft_keys_commit_only_the_prefix() {
    let staged: Vec<u8> = (0..DRAFT_PENDING_BYTES)
        .map(|i| (i / DRAFT_KEY_BYTES) as u8)
        .collect();
    let mut ring = vec![u8::MAX; WINDOW as usize * DRAFT_KEY_BYTES];
    for first in [0, WINDOW as usize - 1, WINDOW as usize * 2 - 3] {
        for keep in 1..=FEW as usize {
            ring.fill(u8::MAX);
            commit_draft_keys(&mut ring, &staged, first, keep);
            for (slot, data) in ring.as_chunks::<DRAFT_KEY_BYTES>().0.iter().enumerate() {
                let relative = (slot + WINDOW as usize - first % WINDOW as usize) % WINDOW as usize;
                let expected = if relative < keep {
                    relative as u8
                } else {
                    u8::MAX
                };
                assert!(data.iter().all(|&v| v == expected));
            }
        }
    }
}

/// Commits the `n` accepted verified tokens' Engram history and DSpark draft window keys.
///
/// # Safety
/// Must follow a matching [`deepseek_verify`] call; `tokens` must hold `n` valid token IDs.
pub unsafe extern "C" fn deepseek_accept(tokens: *const c_int, n: c_int, pos: c_int) {
    // SAFETY: Single engine thread restores `verify_history`, advances `n` tokens, and updates keys.
    unsafe {
        prediction::accept_routes(active as usize, pos, route_steps, n);
        ptr::copy_nonoverlapping(
            (&raw const verify_history).cast::<i32>(),
            history,
            HISTORY_LEN,
        );
        for i in 0..n as usize {
            let tok = *tokens.add(i) as usize;
            *history.add(2) = *history.add(1);
            *history.add(1) = *history;
            *history = *ngram.map.add(tok);
        }
        if opt.draft != 0 {
            // The verify call synchronized the GPU. The staged keys are local to this pass.
            let stored = MAINH;
            let staged = stored.as_slice::<u8>();
            for d in 0..DRAFTS {
                let offset = d as usize * DRAFT_PENDING_BYTES;
                let ring = (*draft_ptr(d)).ring.as_slice_mut::<u8>();
                commit_draft_keys(
                    ring,
                    &staged[offset..offset + DRAFT_PENDING_BYTES],
                    pos as usize,
                    n as usize,
                );
            }
        }
    }
}
