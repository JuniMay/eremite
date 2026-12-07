//! Per-sequence state, copy-on-write paged KV tables, snapshots, and state-file
//! region serialization for Qwen4-35B-A3B.

use core::ffi::{c_float, c_int, c_void};
use core::mem::size_of;
use core::ptr;

use crate::base::{die_msg, xmalloc};
use crate::engine::kv_pages::{
    KvPageBackend, KvPageLayout, KvPageTable, kv_page_backend_gpu, kv_page_table_bytes,
    kv_page_table_fork, kv_page_table_fork_delta_bytes, kv_page_table_free, kv_page_table_init,
    kv_page_table_needs_sync, kv_page_table_prepare_write, kv_page_table_reset_writable,
};
use crate::engine::state_file::{ModelSnapshot, ModelState, SnapshotPart, StateRegion};
use crate::engine::state_growth::StateGrowthPolicy;
use crate::gpu::{
    Buf, Gpu, gpu_commit_residency, gpu_mark_to_free, gpu_round_up_to_pages, gpu_set_resident,
    gpu_try_alloc_required,
};
use crate::memory::{MemorySlot, memory_host_alloc_required, memory_host_free};

use super::params::{
    Q4_GDN_CONV_DIM, Q4_GDN_HD, Q4_GDN_LAYERS, Q4_GDN_STATE_K, Q4_GDN_VH, Q4_HC_HIDDEN,
    Q4_IDX_GROUP, Q4_IDX_HD, Q4_IK_ROW_BYTES, Q4_KV_FP8_IK_BYTE_OFF, Q4_KV_FP8_PAGE_BYTES,
    Q4_KV_FP8_ROW_BYTES, Q4_KV_FP8_SCALES_BYTE_OFF, Q4_KV_FP8_SCALES_ROW_BYTES,
    Q4_KV_FP8_V_BYTE_OFF, Q4_KV_IK_BYTE_OFF, Q4_KV_PAGE_BYTES, Q4_KV_PAGE_GROUPS,
    Q4_KV_PAGE_TOKENS, Q4_KV_ROW_BYTES, Q4_KV_V_BYTE_OFF, Q4_PLE_CONTEXT_LEN, Q4_PLE_STATE_LEN,
    Q4_QSA_LAYERS, Q4_VOCAB,
};

/// Initial page-table array capacity per QSA layer (4 pages = 1,024 tokens).
const KV_TABLE_START_PAGES: c_int = 4;
/// Geometric growth multiplier for page-table capacity.
const KV_TABLE_GROW_FACTOR: c_int = 2;
/// Rounding granularity in pages when growing page tables.
const KV_TABLE_ALIGN_PAGES: c_int = 4;
/// Number of 32-bit integer metadata entries stored inside each snapshot header.
const SNAP_META_LEN: usize = 4;
/// Number of `i32` coordinates stored per 3D M-RoPE position tuple (`(t, h, w, 0)`).
const MROPE_COORDS: usize = 4;

/// Byte length of one Gated DeltaNet layer's BF16 conv1d history (`[3, 8192]`).
pub const GDN_CONV_LAYER_BYTES: usize = Q4_GDN_STATE_K * Q4_GDN_CONV_DIM * size_of::<u16>();
/// Total byte length of Gated DeltaNet conv1d histories across all 30 layers.
pub const GDN_CONV_TOTAL_BYTES: usize = Q4_GDN_LAYERS * GDN_CONV_LAYER_BYTES;
/// Byte length of one Gated DeltaNet layer's FP32 recurrent matrix (`[32, 128, 128]`).
pub const GDN_SSM_LAYER_BYTES: usize = Q4_GDN_VH * Q4_GDN_HD * Q4_GDN_HD * size_of::<f32>();
/// Total byte length of Gated DeltaNet recurrent states across all 30 layers.
pub const GDN_SSM_TOTAL_BYTES: usize = Q4_GDN_LAYERS * GDN_SSM_LAYER_BYTES;
/// Byte length of layer-1 PLE dilated conv1d history (`[9, 8192]` BF16).
pub const PLE_CONV_BYTES: usize = Q4_PLE_STATE_LEN * Q4_HC_HIDDEN * size_of::<u16>();
/// Byte length of one QSA layer's unfinished block-4 indexer key tail (`[4, 128]` BF16).
pub const IDX_TAIL_K_LAYER_BYTES: usize = Q4_IDX_GROUP * Q4_IDX_HD * size_of::<u16>();
/// Total byte length of unfinished indexer key tails across 10 backbone QSA layers.
pub const IDX_TAIL_K_TOTAL_BYTES: usize = Q4_QSA_LAYERS * IDX_TAIL_K_LAYER_BYTES;
/// Byte length of one QSA layer's unfinished block-4 group-start M-RoPE position (`int4`).
pub const IDX_TAIL_POS_LAYER_BYTES: usize = MROPE_COORDS * size_of::<i32>();
/// Total byte length of unfinished indexer tail positions across 10 backbone QSA layers.
pub const IDX_TAIL_POS_TOTAL_BYTES: usize = Q4_QSA_LAYERS * IDX_TAIL_POS_LAYER_BYTES;
/// Byte length of one saved pre-final-mixer 4-stream hidden state (`[4, 2048]` FP32).
pub const LAST_HIDDEN_BYTES: usize = Q4_HC_HIDDEN * size_of::<f32>();
/// Byte length of one full vocabulary FP32 logit vector.
pub const LOGITS_BYTES: usize = Q4_VOCAB * size_of::<f32>();

/// Per-sequence hybrid recurrent, PLE, paged QSA KV, and optional MTP state.
#[repr(C)]
pub struct Qwen4State {
    /// Current logical sequence length matching the live recurrent and tail states.
    pub pos: c_int,
    /// Additive 3D M-RoPE offset for text tokens generated after multimodal spans.
    pub mrope_delta: i32,
    /// Previous two token IDs (`[older, newer]`) feeding layer-1 PLE n-gram hashing.
    pub ple_ctx: [i32; Q4_PLE_CONTEXT_LEN],
    /// Non-zero when MTP KV and hidden buffers are allocated on this state.
    pub has_mtp: c_int,
    /// Non-zero when paged `K` and `V` rows use packed FP8 E4M3 with per-head FP16 scales.
    pub fp8_kv: c_int,
    /// Paged copy-on-write combined `K + V + IK` tables for the 10 QSA layers.
    pub kv: [KvPageTable; Q4_QSA_LAYERS],
    /// Resident BF16 Gated DeltaNet causal convolution histories (`[30, 3, 8192]`).
    pub gdn_conv: Buf,
    /// Resident FP32 Gated DeltaNet recurrent states (`[30, 32, 128, 128]`).
    pub gdn_ssm: Buf,
    /// Resident BF16 layer-1 PLE dilated convolution history (`[9, 8192]`).
    pub ple_conv: Buf,
    /// Resident BF16 unfinished block-4 indexer key tails (`[10, 4, 128]`).
    pub idx_tail_k: Buf,
    /// Resident `int4` group-start M-RoPE positions for unfinished indexer tails (`[10, 4]`).
    pub idx_tail_pos: Buf,
    /// Optional paged `K + V + IK` table for MTP layer 0.
    pub mtp_kv: KvPageTable,
    /// Optional unfinished block-4 indexer key tail (`[4, 128]` BF16) for MTP layer 0.
    pub mtp_tail_k: Buf,
    /// Optional group-start M-RoPE position (`int4`) for MTP layer 0.
    pub mtp_tail_pos: Buf,
    /// Optional pre-final-mixer 4-stream hidden state (`[4, 2048]` FP32) at `pos - 1`.
    pub last_hidden: Buf,
    /// Saved `pos` captured before the most recent speculative `verify` call (`-1` when none).
    pub backup_pos: c_int,
    /// Saved `ple_ctx` captured before `verify` for rejected-draft rollback.
    pub backup_ple_ctx: [i32; Q4_PLE_CONTEXT_LEN],
    /// Saved `mrope_delta` captured before `verify`.
    pub backup_mrope_delta: i32,
}

/// Accounted host snapshot storing rolling recurrent, PLE, and tail states plus optional logits.
#[repr(C)]
pub struct Qwen4Snapshot {
    /// Sequence position captured in this snapshot.
    pub pos: c_int,
    /// Saved 3D M-RoPE text delta at `pos`.
    pub mrope_delta: i32,
    /// Saved 2-token PLE history at `pos`.
    pub ple_ctx: [i32; Q4_PLE_CONTEXT_LEN],
    /// Non-zero when MTP rolling buffers (`last_hidden`, `mtp_tail_*`) are included.
    pub has_mtp: c_int,
    /// Contiguous accounted host buffer containing all rolling state byte regions.
    pub rows: *mut u8,
    /// Byte length of `rows`.
    pub rows_bytes: usize,
    /// Optional accounted host buffer holding `Q4_VOCAB` FP32 logits.
    pub logits: *mut f32,
}

/// Builds the combined `K + V + IK` packed `KvPageLayout` for `max_ctx` tokens.
pub fn kv_layout(max_ctx: c_int, fp8_kv: bool) -> KvPageLayout {
    let max_pages = (max_ctx.max(Q4_KV_PAGE_TOKENS as c_int) as u32)
        .div_ceil(Q4_KV_PAGE_TOKENS as u32) as c_int;
    let growth = StateGrowthPolicy {
        start_cap: KV_TABLE_START_PAGES.min(max_pages.max(1)),
        factor: KV_TABLE_GROW_FACTOR,
        max_step: 0,
        align: KV_TABLE_ALIGN_PAGES,
        max_cap: max_pages.max(1),
    };
    let page_bytes = if fp8_kv {
        Q4_KV_FP8_PAGE_BYTES
    } else {
        Q4_KV_PAGE_BYTES
    };
    KvPageLayout::packed(Q4_KV_PAGE_TOKENS as c_int, page_bytes, growth)
}

/// Returns the rounded byte size of all fixed rolling GPU buffers inside one `Qwen4State`.
pub fn rolling_gpu_bytes(has_mtp: bool) -> usize {
    // SAFETY: `gpu_round_up_to_pages` is a pure page-size rounding query.
    unsafe {
        let mut total = gpu_round_up_to_pages(GDN_CONV_TOTAL_BYTES)
            + gpu_round_up_to_pages(GDN_SSM_TOTAL_BYTES)
            + gpu_round_up_to_pages(PLE_CONV_BYTES)
            + gpu_round_up_to_pages(IDX_TAIL_K_TOTAL_BYTES)
            + gpu_round_up_to_pages(IDX_TAIL_POS_TOTAL_BYTES);
        if has_mtp {
            total += gpu_round_up_to_pages(IDX_TAIL_K_LAYER_BYTES)
                + gpu_round_up_to_pages(IDX_TAIL_POS_LAYER_BYTES)
                + gpu_round_up_to_pages(LAST_HIDDEN_BYTES);
        }
        total
    }
}

/// Returns exact packed rolling payload byte size stored inside a `Qwen4Snapshot`.
pub const fn snapshot_payload_bytes(has_mtp: bool) -> usize {
    let base = GDN_CONV_TOTAL_BYTES
        + GDN_SSM_TOTAL_BYTES
        + PLE_CONV_BYTES
        + IDX_TAIL_K_TOTAL_BYTES
        + IDX_TAIL_POS_TOTAL_BYTES;
    if has_mtp {
        base + IDX_TAIL_K_LAYER_BYTES + IDX_TAIL_POS_LAYER_BYTES + LAST_HIDDEN_BYTES
    } else {
        base
    }
}

/// Returns total accounted host byte size of a `Qwen4Snapshot`.
pub const fn snapshot_total_bytes(has_mtp: bool, with_logits: bool) -> usize {
    snapshot_payload_bytes(has_mtp) + if with_logits { LOGITS_BYTES } else { 0 }
}

/// Allocates a zeroed, resident Metal GPU buffer in `slot`, returning an empty `Buf` on refusal.
unsafe fn alloc_zero_resident(gpu: *mut Gpu, slot: *mut MemorySlot, bytes: usize) -> Buf {
    // SAFETY: Caller supplies live `gpu` and `slot`.
    unsafe {
        let buf = gpu_try_alloc_required(gpu, slot, bytes);
        if !buf.obj.is_null() {
            ptr::write_bytes(buf.ptr, 0, bytes);
            gpu_set_resident(&raw const buf, 1);
        }
        buf
    }
}

/// Allocates a fresh empty `Qwen4State` accounted under `slot`, or null on refusal.
///
/// # Safety
/// `gpu` and `slot` must point to live initialized handles.
pub unsafe fn alloc_state(
    gpu: *mut Gpu,
    slot: *mut MemorySlot,
    max_ctx: c_int,
    eos_token_id: i32,
    has_mtp: bool,
    fp8_kv: bool,
) -> *mut Qwen4State {
    // SAFETY: Allocates zeroed struct, initializes page tables and resident GPU state buffers.
    unsafe {
        let s = xmalloc(size_of::<Qwen4State>()).cast::<Qwen4State>();
        ptr::write_bytes(s, 0, 1);
        (*s).ple_ctx = [eos_token_id; Q4_PLE_CONTEXT_LEN];
        (*s).has_mtp = c_int::from(has_mtp);
        (*s).fp8_kv = c_int::from(fp8_kv);
        (*s).backup_pos = -1;
        (*s).backup_ple_ctx = [eos_token_id; Q4_PLE_CONTEXT_LEN];

        let backend = kv_page_backend_gpu(gpu, slot);
        let layout = kv_layout(max_ctx, fp8_kv);
        for l in 0..Q4_QSA_LAYERS {
            kv_page_table_init(&raw mut (*s).kv[l], backend, &raw const layout);
        }
        if has_mtp {
            kv_page_table_init(&raw mut (*s).mtp_kv, backend, &raw const layout);
        }

        (*s).gdn_conv = alloc_zero_resident(gpu, slot, GDN_CONV_TOTAL_BYTES);
        (*s).gdn_ssm = alloc_zero_resident(gpu, slot, GDN_SSM_TOTAL_BYTES);
        (*s).ple_conv = alloc_zero_resident(gpu, slot, PLE_CONV_BYTES);
        (*s).idx_tail_k = alloc_zero_resident(gpu, slot, IDX_TAIL_K_TOTAL_BYTES);
        (*s).idx_tail_pos = alloc_zero_resident(gpu, slot, IDX_TAIL_POS_TOTAL_BYTES);

        let mut ok = !(*s).gdn_conv.obj.is_null()
            && !(*s).gdn_ssm.obj.is_null()
            && !(*s).ple_conv.obj.is_null()
            && !(*s).idx_tail_k.obj.is_null()
            && !(*s).idx_tail_pos.obj.is_null();

        if ok && has_mtp {
            (*s).mtp_tail_k = alloc_zero_resident(gpu, slot, IDX_TAIL_K_LAYER_BYTES);
            (*s).mtp_tail_pos = alloc_zero_resident(gpu, slot, IDX_TAIL_POS_LAYER_BYTES);
            (*s).last_hidden = alloc_zero_resident(gpu, slot, LAST_HIDDEN_BYTES);
            ok = !(*s).mtp_tail_k.obj.is_null()
                && !(*s).mtp_tail_pos.obj.is_null()
                && !(*s).last_hidden.obj.is_null();
        }

        if !ok {
            free_state(s);
            return ptr::null_mut();
        }
        gpu_commit_residency(gpu);
        s
    }
}

/// Releases all paged KV tables and rolling GPU buffers owned by `s` and frees `s`.
///
/// # Safety
/// `s` must be null or uniquely owned from [`alloc_state`].
pub unsafe fn free_state(s: *mut Qwen4State) {
    if s.is_null() {
        return;
    }
    // SAFETY: Caller transfers unique ownership of `s`.
    unsafe {
        for l in 0..Q4_QSA_LAYERS {
            kv_page_table_free(&raw mut (*s).kv[l]);
        }
        if (*s).has_mtp != 0 {
            kv_page_table_free(&raw mut (*s).mtp_kv);
        }
        for buf in [
            &raw mut (*s).gdn_conv,
            &raw mut (*s).gdn_ssm,
            &raw mut (*s).ple_conv,
            &raw mut (*s).idx_tail_k,
            &raw mut (*s).idx_tail_pos,
            &raw mut (*s).mtp_tail_k,
            &raw mut (*s).mtp_tail_pos,
            &raw mut (*s).last_hidden,
        ] {
            if !(*buf).obj.is_null() {
                gpu_mark_to_free(buf);
            }
        }
        libc::free(s.cast::<c_void>());
    }
}

/// Returns total byte footprint of `s` (or a new state if `s` is null) grown to `positions`.
///
/// # Safety
/// When non-null, `s` must point to a live `Qwen4State`.
pub unsafe fn state_bytes(
    gpu: *mut Gpu,
    slot: *mut MemorySlot,
    max_ctx: c_int,
    has_mtp: bool,
    fp8_kv: bool,
    s: *const Qwen4State,
    positions: c_int,
) -> usize {
    let backend: KvPageBackend = kv_page_backend_gpu(gpu, slot);
    let (mtp, use_fp8) = if s.is_null() {
        (has_mtp, fp8_kv)
    } else {
        // SAFETY: Non-null `s` is valid per caller contract.
        unsafe { ((*s).has_mtp != 0, (*s).fp8_kv != 0) }
    };
    let layout = kv_layout(max_ctx, use_fp8);
    let mut total = rolling_gpu_bytes(mtp);
    // SAFETY: `kv_page_table_bytes` accepts null `t` when estimating a fresh state.
    unsafe {
        for l in 0..Q4_QSA_LAYERS {
            let tbl = if s.is_null() {
                ptr::null()
            } else {
                &raw const (*s).kv[l]
            };
            total += kv_page_table_bytes(tbl, &raw const backend, &raw const layout, positions);
        }
        if mtp {
            let tbl = if s.is_null() {
                ptr::null()
            } else {
                &raw const (*s).mtp_kv
            };
            total += kv_page_table_bytes(tbl, &raw const backend, &raw const layout, positions);
        }
    }
    total
}

/// Returns incremental bytes required to fork `positions` from `src` up to `target_positions`.
///
/// # Safety
/// `src` must point to a live `Qwen4State`.
pub unsafe fn state_copy_bytes(
    src: *const Qwen4State,
    positions: c_int,
    target_positions: c_int,
) -> usize {
    // SAFETY: Caller supplies a live `src`.
    unsafe {
        let mtp = (*src).has_mtp != 0;
        let mut total = rolling_gpu_bytes(mtp);
        for l in 0..Q4_QSA_LAYERS {
            total += kv_page_table_fork_delta_bytes(
                &raw const (*src).kv[l],
                positions,
                target_positions,
            );
        }
        if mtp {
            total += kv_page_table_fork_delta_bytes(
                &raw const (*src).mtp_kv,
                positions,
                target_positions,
            );
        }
        total
    }
}

/// Returns whether preparing writes over `[pos, pos + count)` on any QSA table needs a GPU sync.
///
/// # Safety
/// `s` must point to a live `Qwen4State`.
pub unsafe fn state_needs_kv_sync(s: *const Qwen4State, pos: c_int, count: c_int) -> bool {
    // SAFETY: Caller supplies a live `s`.
    unsafe {
        for l in 0..Q4_QSA_LAYERS {
            if kv_page_table_needs_sync(&raw const (*s).kv[l], pos, count) != 0 {
                return true;
            }
        }
        false
    }
}

/// Ensures writable private KV pages covering `[pos, pos + count)` on all 10 QSA layers.
///
/// Returns `false` if any page or page-table allocation is refused by the memory governor.
///
/// # Safety
/// `s` must point to a live `Qwen4State` and in-flight GPU work must already be synced if required.
pub unsafe fn state_prepare_kv_write(s: *mut Qwen4State, pos: c_int, count: c_int) -> bool {
    // SAFETY: Caller supplies a live `s`.
    unsafe {
        for l in 0..Q4_QSA_LAYERS {
            if kv_page_table_prepare_write(&raw mut (*s).kv[l], pos, count) == 0 {
                return false;
            }
        }
        true
    }
}

/// Ensures writable private KV pages covering `[pos, pos + count)` on MTP layer 0.
///
/// # Safety
/// `s` must point to a live `Qwen4State` with `has_mtp != 0`.
pub unsafe fn state_prepare_mtp_kv_write(s: *mut Qwen4State, pos: c_int, count: c_int) -> bool {
    // SAFETY: Caller supplies a live `s` with initialized `mtp_kv`.
    unsafe { kv_page_table_prepare_write(&raw mut (*s).mtp_kv, pos, count) != 0 }
}

/// Resets `s` back to position 0, zeroing rolling recurrent, PLE, and tail buffers.
///
/// # Safety
/// `s` must point to a live `Qwen4State` with no in-flight GPU commands referencing it.
pub unsafe fn reset_rolling_state(s: *mut Qwen4State, eos_token_id: i32) {
    // SAFETY: Caller ensures GPU work referencing `s` has completed.
    unsafe {
        (*s).pos = 0;
        (*s).mrope_delta = 0;
        (*s).ple_ctx = [eos_token_id; Q4_PLE_CONTEXT_LEN];
        (*s).backup_pos = -1;
        (*s).backup_ple_ctx = [eos_token_id; Q4_PLE_CONTEXT_LEN];
        (*s).backup_mrope_delta = 0;
        ptr::write_bytes((*s).gdn_conv.ptr, 0, GDN_CONV_TOTAL_BYTES);
        ptr::write_bytes((*s).gdn_ssm.ptr, 0, GDN_SSM_TOTAL_BYTES);
        ptr::write_bytes((*s).ple_conv.ptr, 0, PLE_CONV_BYTES);
        ptr::write_bytes((*s).idx_tail_k.ptr, 0, IDX_TAIL_K_TOTAL_BYTES);
        ptr::write_bytes((*s).idx_tail_pos.ptr, 0, IDX_TAIL_POS_TOTAL_BYTES);
        if (*s).has_mtp != 0 {
            ptr::write_bytes((*s).mtp_tail_k.ptr, 0, IDX_TAIL_K_LAYER_BYTES);
            ptr::write_bytes((*s).mtp_tail_pos.ptr, 0, IDX_TAIL_POS_LAYER_BYTES);
            ptr::write_bytes((*s).last_hidden.ptr, 0, LAST_HIDDEN_BYTES);
        }
    }
}

/// Forks immutable prefix KV pages before `positions` from `src` into `dst` (CoW shared).
///
/// # Safety
/// `dst` and `src` must point to live `Qwen4State` instances with no conflicting in-flight GPU work.
pub unsafe fn copy_state(dst: *mut Qwen4State, src: *const Qwen4State, positions: c_int) {
    // SAFETY: Caller synced in-flight GPU work referencing `src` and `dst`.
    unsafe {
        for l in 0..Q4_QSA_LAYERS {
            if kv_page_table_fork(&raw mut (*dst).kv[l], &raw const (*src).kv[l], positions) == 0 {
                die_msg("qwen4: out of memory forking KV page table");
            }
        }
        if (*dst).has_mtp != 0 && (*src).has_mtp != 0 {
            let mtp_pos = positions.min((*src).mtp_kv.npages * (Q4_KV_PAGE_TOKENS as c_int));
            if kv_page_table_fork(&raw mut (*dst).mtp_kv, &raw const (*src).mtp_kv, mtp_pos) == 0 {
                die_msg("qwen4: out of memory forking MTP KV page table");
            }
        }
        (*dst).pos = positions;
        (*dst).mrope_delta = (*src).mrope_delta;
        (*dst).ple_ctx = (*src).ple_ctx;
        (*dst).backup_pos = -1;
        ptr::copy_nonoverlapping(
            (*src).gdn_conv.ptr,
            (*dst).gdn_conv.ptr,
            GDN_CONV_TOTAL_BYTES,
        );
        ptr::copy_nonoverlapping((*src).gdn_ssm.ptr, (*dst).gdn_ssm.ptr, GDN_SSM_TOTAL_BYTES);
        ptr::copy_nonoverlapping((*src).ple_conv.ptr, (*dst).ple_conv.ptr, PLE_CONV_BYTES);
        ptr::copy_nonoverlapping(
            (*src).idx_tail_k.ptr,
            (*dst).idx_tail_k.ptr,
            IDX_TAIL_K_TOTAL_BYTES,
        );
        ptr::copy_nonoverlapping(
            (*src).idx_tail_pos.ptr,
            (*dst).idx_tail_pos.ptr,
            IDX_TAIL_POS_TOTAL_BYTES,
        );
        if (*dst).has_mtp != 0 && (*src).has_mtp != 0 {
            ptr::copy_nonoverlapping(
                (*src).mtp_tail_k.ptr,
                (*dst).mtp_tail_k.ptr,
                IDX_TAIL_K_LAYER_BYTES,
            );
            ptr::copy_nonoverlapping(
                (*src).mtp_tail_pos.ptr,
                (*dst).mtp_tail_pos.ptr,
                IDX_TAIL_POS_LAYER_BYTES,
            );
            ptr::copy_nonoverlapping(
                (*src).last_hidden.ptr,
                (*dst).last_hidden.ptr,
                LAST_HIDDEN_BYTES,
            );
        }
    }
}

/// Captures a snapshot of `s`'s rolling recurrent, PLE, and tail state at `pos` plus optional logits.
///
/// # Safety
/// `slot` and `s` must be live; in-flight GPU work touching `s` must be synced.
pub unsafe fn take_snapshot(
    slot: *mut MemorySlot,
    s: *mut Qwen4State,
    pos: c_int,
    logits: *const c_float,
) -> *mut Qwen4Snapshot {
    // SAFETY: Caller supplies synced `s` and live `slot`.
    unsafe {
        let has_mtp = (*s).has_mtp != 0;
        let rows_bytes = snapshot_payload_bytes(has_mtp);
        let rows = memory_host_alloc_required(slot, rows_bytes).cast::<u8>();
        if rows.is_null() {
            return ptr::null_mut();
        }
        let logits_buf = if logits.is_null() {
            ptr::null_mut()
        } else {
            let p = memory_host_alloc_required(slot, LOGITS_BYTES).cast::<f32>();
            if p.is_null() {
                memory_host_free(slot, rows.cast::<c_void>());
                return ptr::null_mut();
            }
            ptr::copy_nonoverlapping(logits, p, Q4_VOCAB);
            p
        };

        let mut off = 0usize;
        for (src, len) in [
            ((*s).gdn_conv.ptr.cast_const(), GDN_CONV_TOTAL_BYTES),
            ((*s).gdn_ssm.ptr.cast_const(), GDN_SSM_TOTAL_BYTES),
            ((*s).ple_conv.ptr.cast_const(), PLE_CONV_BYTES),
            ((*s).idx_tail_k.ptr.cast_const(), IDX_TAIL_K_TOTAL_BYTES),
            ((*s).idx_tail_pos.ptr.cast_const(), IDX_TAIL_POS_TOTAL_BYTES),
        ] {
            ptr::copy_nonoverlapping(src, rows.add(off), len);
            off += len;
        }
        if has_mtp {
            for (src, len) in [
                ((*s).mtp_tail_k.ptr.cast_const(), IDX_TAIL_K_LAYER_BYTES),
                ((*s).mtp_tail_pos.ptr.cast_const(), IDX_TAIL_POS_LAYER_BYTES),
                ((*s).last_hidden.ptr.cast_const(), LAST_HIDDEN_BYTES),
            ] {
                ptr::copy_nonoverlapping(src, rows.add(off), len);
                off += len;
            }
        }
        debug_assert_eq!(off, rows_bytes);

        let snap = xmalloc(size_of::<Qwen4Snapshot>()).cast::<Qwen4Snapshot>();
        ptr::write(
            snap,
            Qwen4Snapshot {
                pos,
                mrope_delta: (*s).mrope_delta,
                ple_ctx: (*s).ple_ctx,
                has_mtp: (*s).has_mtp,
                rows,
                rows_bytes,
                logits: logits_buf,
            },
        );
        snap
    }
}

/// Restores a snapshot's rolling recurrent, PLE, and tail state into `s`.
///
/// # Safety
/// `s` and `snap` must be live and no in-flight GPU work may reference `s`.
pub unsafe fn restore_snapshot(s: *mut Qwen4State, snap: *const Qwen4Snapshot) {
    // SAFETY: Caller supplies synced `s` and live `snap`.
    unsafe {
        (*s).pos = (*snap).pos;
        (*s).mrope_delta = (*snap).mrope_delta;
        (*s).ple_ctx = (*snap).ple_ctx;
        (*s).backup_pos = -1;
        let rows = (*snap).rows;
        let mut off = 0usize;
        for (dst, len) in [
            ((*s).gdn_conv.ptr, GDN_CONV_TOTAL_BYTES),
            ((*s).gdn_ssm.ptr, GDN_SSM_TOTAL_BYTES),
            ((*s).ple_conv.ptr, PLE_CONV_BYTES),
            ((*s).idx_tail_k.ptr, IDX_TAIL_K_TOTAL_BYTES),
            ((*s).idx_tail_pos.ptr, IDX_TAIL_POS_TOTAL_BYTES),
        ] {
            ptr::copy_nonoverlapping(rows.add(off), dst, len);
            off += len;
        }
        if (*s).has_mtp != 0 && (*snap).has_mtp != 0 {
            for (dst, len) in [
                ((*s).mtp_tail_k.ptr, IDX_TAIL_K_LAYER_BYTES),
                ((*s).mtp_tail_pos.ptr, IDX_TAIL_POS_LAYER_BYTES),
                ((*s).last_hidden.ptr, LAST_HIDDEN_BYTES),
            ] {
                ptr::copy_nonoverlapping(rows.add(off), dst, len);
                off += len;
            }
        }
    }
}

/// Frees a `Qwen4Snapshot` and releases its accounted host buffers from `slot`.
///
/// # Safety
/// `slot` must match the allocation slot and `snap` must be null or uniquely owned.
pub unsafe fn free_snapshot(slot: *mut MemorySlot, snap: *mut Qwen4Snapshot) {
    if snap.is_null() {
        return;
    }
    // SAFETY: Transfers unique ownership of `snap` and releases its host buffers.
    unsafe {
        if !(*snap).rows.is_null() {
            memory_host_free(slot, (*snap).rows.cast::<c_void>());
        }
        if !(*snap).logits.is_null() {
            memory_host_free(slot, (*snap).logits.cast::<c_void>());
        }
        libc::free(snap.cast::<c_void>());
    }
}

/// Allocates an empty snapshot matching `meta` (`[pos, mrope_delta, ple_ctx0, ple_ctx1]`).
///
/// # Safety
/// `slot` must be live; `meta` must point to `nmeta` readable `i32` values when `nmeta > 0`.
pub unsafe fn alloc_empty_snapshot(
    slot: *mut MemorySlot,
    has_mtp: bool,
    eos_token_id: i32,
    meta: *const i32,
    nmeta: c_int,
    with_logits: c_int,
) -> *mut Qwen4Snapshot {
    // SAFETY: Validates metadata slice length before dereferencing.
    unsafe {
        let mut pos = 0i32;
        let mut delta = 0i32;
        let mut ple_ctx = [eos_token_id; Q4_PLE_CONTEXT_LEN];
        if !meta.is_null() && nmeta >= SNAP_META_LEN as c_int {
            pos = *meta;
            delta = *meta.add(1);
            ple_ctx = [*meta.add(2), *meta.add(3)];
        }
        let rows_bytes = snapshot_payload_bytes(has_mtp);
        let rows = memory_host_alloc_required(slot, rows_bytes).cast::<u8>();
        if rows.is_null() {
            return ptr::null_mut();
        }
        ptr::write_bytes(rows, 0, rows_bytes);
        let logits_buf = if with_logits != 0 {
            let p = memory_host_alloc_required(slot, LOGITS_BYTES).cast::<f32>();
            if p.is_null() {
                memory_host_free(slot, rows.cast::<c_void>());
                return ptr::null_mut();
            }
            ptr::write_bytes(p, 0, Q4_VOCAB);
            p
        } else {
            ptr::null_mut()
        };
        let snap = xmalloc(size_of::<Qwen4Snapshot>()).cast::<Qwen4Snapshot>();
        ptr::write(
            snap,
            Qwen4Snapshot {
                pos,
                mrope_delta: delta,
                ple_ctx,
                has_mtp: c_int::from(has_mtp),
                rows,
                rows_bytes,
                logits: logits_buf,
            },
        );
        snap
    }
}

/// Exports paged `K`, `V`, block-4 compressed `IK`, and (for FP8 KV) paired scale `StateRegion`s.
///
/// # Safety
/// `out` must hold at least `4 * (Q4_QSA_LAYERS + 1)` writable `StateRegion` entries.
pub unsafe fn write_state_regions(
    raw_state: *mut ModelState,
    positions: c_int,
    prepare: c_int,
    has_mtp_global: bool,
    fp8_kv_global: bool,
    out: *mut StateRegion,
) -> c_int {
    let s = raw_state.cast::<Qwen4State>();
    let (has_mtp, fp8_kv) = if s.is_null() {
        (has_mtp_global, fp8_kv_global)
    } else {
        // SAFETY: Non-null `s` is live per caller contract.
        unsafe { ((*s).has_mtp != 0, (*s).fp8_kv != 0) }
    };
    let (kv_row_bytes, v_byte_off, ik_byte_off) = if fp8_kv {
        (
            Q4_KV_FP8_ROW_BYTES,
            Q4_KV_FP8_V_BYTE_OFF,
            Q4_KV_FP8_IK_BYTE_OFF,
        )
    } else {
        (Q4_KV_ROW_BYTES, Q4_KV_V_BYTE_OFF, Q4_KV_IK_BYTE_OFF)
    };
    // SAFETY: Caller passes writable `out` and synced `s` when `prepare != 0`.
    unsafe {
        if !s.is_null() && prepare != 0 {
            for l in 0..Q4_QSA_LAYERS {
                if kv_page_table_reset_writable(&raw mut (*s).kv[l], positions) == 0 {
                    return -1;
                }
            }
            if has_mtp && kv_page_table_reset_writable(&raw mut (*s).mtp_kv, positions) == 0 {
                return -1;
            }
            (*s).pos = positions;
        }
        let mut n = 0usize;
        let emit_table = |tbl: *const KvPageTable, dst: *mut StateRegion, idx: &mut usize| {
            let ptrs = if tbl.is_null() {
                ptr::null_mut()
            } else {
                (*tbl).host_ptrs.cast::<c_void>()
            };
            *dst.add(*idx) = StateRegion {
                data: ptrs,
                unit: kv_row_bytes as u32,
                ratio: 1,
                guard: 0,
                lag: 0,
                page_rows: Q4_KV_PAGE_TOKENS as u32,
                page_offset: 0,
            };
            *idx += 1;
            *dst.add(*idx) = StateRegion {
                data: ptrs,
                unit: kv_row_bytes as u32,
                ratio: 1,
                guard: 0,
                lag: 0,
                page_rows: Q4_KV_PAGE_TOKENS as u32,
                page_offset: v_byte_off,
            };
            *idx += 1;
            *dst.add(*idx) = StateRegion {
                data: ptrs,
                unit: Q4_IK_ROW_BYTES as u32,
                ratio: Q4_IDX_GROUP as u32,
                guard: 0,
                lag: 0,
                page_rows: Q4_KV_PAGE_GROUPS as u32,
                page_offset: ik_byte_off,
            };
            *idx += 1;
            if fp8_kv {
                *dst.add(*idx) = StateRegion {
                    data: ptrs,
                    unit: Q4_KV_FP8_SCALES_ROW_BYTES as u32,
                    ratio: 1,
                    guard: 0,
                    lag: 0,
                    page_rows: Q4_KV_PAGE_TOKENS as u32,
                    page_offset: Q4_KV_FP8_SCALES_BYTE_OFF,
                };
                *idx += 1;
            }
        };
        for l in 0..Q4_QSA_LAYERS {
            let tbl = if s.is_null() {
                ptr::null()
            } else {
                &raw const (*s).kv[l]
            };
            emit_table(tbl, out, &mut n);
        }
        if has_mtp {
            let tbl = if s.is_null() {
                ptr::null()
            } else {
                &raw const (*s).mtp_kv
            };
            emit_table(tbl, out, &mut n);
        }
        n as c_int
    }
}

/// Exports rolling `SnapshotPart` entries and integer metadata for `snap` or `state`.
///
/// # Safety
/// `parts` must hold at least 9 entries; `meta` must hold at least 4 entries when non-null.
pub unsafe fn write_snapshot_parts(
    raw_snap: *mut ModelSnapshot,
    raw_state: *mut ModelState,
    pos: c_int,
    parts: *mut SnapshotPart,
    meta: *mut i32,
    nmeta: *mut c_int,
) -> c_int {
    // SAFETY: Caller guarantees valid output slices and at least one of `raw_snap` / `raw_state`.
    unsafe {
        if !raw_snap.is_null() {
            let snap = raw_snap.cast::<Qwen4Snapshot>();
            if !meta.is_null() {
                *meta = (*snap).pos;
                *meta.add(1) = (*snap).mrope_delta;
                *meta.add(2) = (*snap).ple_ctx[0];
                *meta.add(3) = (*snap).ple_ctx[1];
            }
            if !nmeta.is_null() {
                *nmeta = SNAP_META_LEN as c_int;
            }
            let mut n = 0usize;
            *parts.add(n) = SnapshotPart {
                data: (*snap).rows.cast::<c_void>(),
                bytes: (*snap).rows_bytes,
            };
            n += 1;
            if !(*snap).logits.is_null() {
                *parts.add(n) = SnapshotPart {
                    data: (*snap).logits.cast::<c_void>(),
                    bytes: LOGITS_BYTES,
                };
                n += 1;
            }
            return n as c_int;
        }
        if !raw_state.is_null() {
            let s = raw_state.cast::<Qwen4State>();
            if !meta.is_null() {
                *meta = pos;
                *meta.add(1) = (*s).mrope_delta;
                *meta.add(2) = (*s).ple_ctx[0];
                *meta.add(3) = (*s).ple_ctx[1];
            }
            if !nmeta.is_null() {
                *nmeta = SNAP_META_LEN as c_int;
            }
            let mut n = 0usize;
            for (ptr_b, len) in [
                ((*s).gdn_conv.ptr, GDN_CONV_TOTAL_BYTES),
                ((*s).gdn_ssm.ptr, GDN_SSM_TOTAL_BYTES),
                ((*s).ple_conv.ptr, PLE_CONV_BYTES),
                ((*s).idx_tail_k.ptr, IDX_TAIL_K_TOTAL_BYTES),
                ((*s).idx_tail_pos.ptr, IDX_TAIL_POS_TOTAL_BYTES),
            ] {
                *parts.add(n) = SnapshotPart {
                    data: ptr_b.cast::<c_void>(),
                    bytes: len,
                };
                n += 1;
            }
            if (*s).has_mtp != 0 {
                for (ptr_b, len) in [
                    ((*s).mtp_tail_k.ptr, IDX_TAIL_K_LAYER_BYTES),
                    ((*s).mtp_tail_pos.ptr, IDX_TAIL_POS_LAYER_BYTES),
                    ((*s).last_hidden.ptr, LAST_HIDDEN_BYTES),
                ] {
                    *parts.add(n) = SnapshotPart {
                        data: ptr_b.cast::<c_void>(),
                        bytes: len,
                    };
                    n += 1;
                }
            }
            return n as c_int;
        }
        if !nmeta.is_null() {
            *nmeta = 0;
        }
        0
    }
}
