//! DeepSeek V4.1 Flash model family: C-ABI exports, `deepseek_ops`, and typed Rust wrappers.
//!
//! Includes image patch preprocessing (`image`), ICU-normalized Engram hashing (`engram`),
//! causal decoder prefill pruning (`prefill`), packed FP4 paged KV states and cooperative passes
//! (`state`), Metal compute dispatch with concurrent prefill, fused `hc_post`, ready-expert
//! commit ordering, and DSpark speculation (`kernels`), the ViT/aligner vision encoder and
//! microbenchmarks (`vision`), and [`DeepSeekModel`] (`traits_impl`).

use core::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use core::ptr;

use crate::base::die_msg;
use crate::bytes::{ActiveExpertsPerLayer, ExpertsPerLayer, RoutedGeometry, RoutedLayers};
use crate::engine::expert_store::{
    expert_store_bytes, expert_store_set_other_passes, expert_store_set_request_running,
};
use crate::engine::media::Media;
use crate::engine::pass::PassWait;
use crate::engine::sampling::{DraftPreview, Sampler};
use crate::engine::state_file::{KeptPrefix, SnapshotPart, StateRegion, TotalPositions};
use crate::engine::tokenizer::MEDIA_MARK_BYTE;
use crate::engine::weights::{weight_group_resident_bytes, weight_group_slot};
use crate::gpu::gpu_times;
use crate::memory::MemorySlot;
use crate::model::abi::{ModelCounters, ModelOps, ModelPlan, ModelSnapshot, ModelState};
use crate::model::{engine_idle_moe, engine_is_loaded_moe, engine_load_moe};

/// Engram n-gram tokenizer compression and hash-table layout.
pub mod engram;
/// Image decoding, Lanczos-3 bicubic resizing, BF16 patching, and 2D ViT RoPE.
pub mod image;
/// Forward pass, attention, MoE routing, Engram reads, prefill, DSpark draft, and verification.
mod kernels;
/// Zero-overhead Metal, expert-store, I/O, and thread-pool dispatch wrappers.
mod ops;
/// Online expert scheduling and verification cost estimates.
mod prediction;
/// Causal dependency plan for pruned DeepSeek decoder prefills.
pub mod prefill;
/// Lossless E8M0 storage and lifecycle for native MXFP4 routed experts.
mod scales;
/// Global runtime state, checkpoint loading, workspace sizing, states, snapshots, and passes.
mod state;
/// Safe typestate and trait wrappers (`DeepSeekModel`).
mod traits_impl;
/// Shape constants and `#[repr(C)]` ABI/Metal parameter structs.
mod types;
/// ViT + aligner vision encoder and kernel bandwidth benchmark suite.
mod vision;

#[cfg(test)]
mod checkpoint_tests;
#[cfg(test)]
mod tests;

pub use engram::{Engram, engram_free, engram_init};
pub use image::{image_open, image_rope};
pub use kernels::{
    deepseek_accept, deepseek_decode_rows, deepseek_forward, deepseek_last_forward_info,
    deepseek_prefill, deepseek_propose_drafts, deepseek_read_routes, deepseek_replay_rows,
    deepseek_replay_start, deepseek_rewind_margin, deepseek_verify,
};
pub use prefill::{PrefillPrune, PruneParams, prefill_prune_plan};
pub use state::{
    decode_gpu_s, decode_rows, decode_s, decode_stats, deepseek_continue_at, deepseek_dense_bytes,
    deepseek_load, deepseek_pass_begin, deepseek_pass_end, deepseek_pass_new,
    deepseek_restore_rewind_point, deepseek_save_rewind_point, deepseek_set_state_in_use,
    deepseek_snapshot_bytes, deepseek_snapshot_extent, deepseek_snapshot_free,
    deepseek_snapshot_logits, deepseek_snapshot_pos, deepseek_snapshot_restore,
    deepseek_snapshot_take, deepseek_state_bytes, deepseek_state_copy, deepseek_state_copy_bytes,
    deepseek_state_free, deepseek_state_new, deepseek_workspace_bytes, deepseek_zero_state,
    expert_span, expert_spans, prefill_layer, prefill_n, prefill_rows, prefill_stats,
    startup_kernel_names, validate_gguf_experts,
};
pub use traits_impl::{
    DeepSeekModel, DeepSeekModelOptions, DeepSeekSnapshot, DeepSeekState, DeepSeekStore,
    DeepSeekWeights, DeepSeekWorkspace,
};
pub use types::{
    BATCH_ROWS, BLOCK, CACHE_LAYERS, CED_TOKENS, DIM, DRAFT_EXPERTS, DRAFT_TOPK, DRAFTS,
    DS_KV_PAGE_TOKENS, DeepSeekForwardInfo, ENGRAM_DIM, ENGRAM_ROWS, EXPERTS, ExpertRef, HC,
    HC_EPS, HEAD_DIM, HEADS, IDX_DIM, IDX_HEADS, IDX_TOPK, IMAGE_TOKEN, INTER, LAYERS, MIX, NOISE,
    NORM_EPS, OGROUPS, ORANK, PREDICT, QRANK, REWIND, ROPE_DIM, STREAM_BYTES, Snapshot, State,
    TOPK, VERIFY_DRAFTS, VIT_K, VOCAB, WINDOW,
};
pub use vision::{deepseek_encode_image, deepseek_run_bench, deepseek_set_prefill_images};

use state::{
    active, all_logits, core_weights, deepseek_pass_release, end_token, experts_store, gpu, opt,
    other_passes, parked, phase_s, required_bytes, snapshot_alloc, snapshot_parts, state_regions,
    vision_weights,
};
use types::{CHAT_MAX_IMAGES, PHASE_BUCKETS, SyncCStrPtr};

/// Describes the allowed bounded decoder replay setting.
pub fn ced_error() -> String {
    format!(
        "ced takes off or {} to {} replay tokens",
        CED_TOKENS.start(),
        CED_TOKENS.end()
    )
}

/// Space beyond the attention window shared by live decoding and saved snapshots.
fn rewind_rows(draft: c_int, lookup: c_int) -> c_int {
    REWIND.max(draft).max(lookup)
}

/// Describe packed rows and the rolling attention ring used when restoring a snapshot.
///
/// # Safety
/// The active family options must belong to DeepSeek.
pub(super) unsafe fn saved_layout(
    options: &crate::model::Options,
    layout: &mut crate::saved::Layout,
) {
    // SAFETY: The engine selects this callback with the DeepSeek operations table.
    layout.packed = unsafe { options.family.deepseek.packed_state_rows != 0 };
    layout.ring_rows = (WINDOW + rewind_rows(options.draft, options.lookup)) as u32;
    layout.draft_buffers = options.draft > 0;
}

/// Serialized state region and snapshot format version for DeepSeek V4.1.
const STATE_VERSION: c_int = 1;

/// Baseline decode row count captured at `ds_report(..., at == 0, ...)`.
static mut REPORT_ROWS0: u64 = 0;
/// Baseline unique expert request count captured at `ds_report(..., at == 0, ...)`.
static mut REPORT_UNIQUE0: u64 = 0;
/// Resizable workspace byte count captured immediately after prefill.
static mut REPORT_WORKSPACE: u64 = 0;
/// Baseline per-phase decode timing buckets captured after prefill.
static mut REPORT_PHASE0: [c_double; PHASE_BUCKETS] = [0.0; PHASE_BUCKETS];
/// Baseline cumulative GPU idle seconds captured after prefill.
static mut REPORT_GAP0: c_double = 0.0;

/// Null-terminated list of checkpoint `model_type` strings accepted by DeepSeek V4.1.
static DS_TYPES: [SyncCStrPtr; 2] = [
    SyncCStrPtr(c"deepseek_v41".as_ptr()),
    SyncCStrPtr(ptr::null()),
];

/// Binds sequence state `s` as the active state when it is not already bound.
unsafe fn use_state(s: *mut ModelState) {
    let st = s.cast::<State>();
    // SAFETY: Single engine thread manages `active`.
    unsafe {
        if st != active {
            deepseek_set_state_in_use(st);
        }
    }
}

/// Binds the empty `parked` state when `s` is currently active before freeing or overwriting `s`.
unsafe fn park(s: *const ModelState) {
    // SAFETY: Single engine thread manages `active` and `parked`.
    unsafe {
        if s.cast::<State>() == active.cast_const() {
            deepseek_set_state_in_use(&raw mut parked);
        }
    }
}

/// Returns the fixed DeepSeek vocabulary size (`VOCAB`).
unsafe extern "C" fn ds_vocab() -> c_int {
    VOCAB
}

/// Returns the maximum concurrent sequences decoded in one batched pass (`BATCH_ROWS`).
unsafe extern "C" fn ds_max_rows() -> c_int {
    BATCH_ROWS
}

/// Returns the maximum verification pass row count (`VERIFY_DRAFTS + 1`).
unsafe extern "C" fn ds_max_verify() -> c_int {
    VERIFY_DRAFTS + 1
}

/// Returns the active DSpark draft block length (`opt.draft`).
unsafe extern "C" fn ds_draft_block() -> c_int {
    // SAFETY: Single engine thread reads `opt`.
    unsafe { opt.draft }
}

/// Returns the active sliding-window rewind margin.
unsafe extern "C" fn ds_rewind() -> c_int {
    // SAFETY: Delegates to `deepseek_rewind_margin`.
    unsafe { deepseek_rewind_margin() }
}

/// Returns `1` when `token` equals the checkpoint's `eos_token_id`, else `0`.
unsafe extern "C" fn ds_stop(token: c_int) -> c_int {
    // SAFETY: Single engine thread reads `end_token`.
    unsafe { c_int::from(token == end_token) }
}

/// Allocates a new opaque sequence state, or returns null on memory refusal.
unsafe extern "C" fn ds_state_new() -> *mut ModelState {
    // SAFETY: Delegates to `deepseek_state_new`.
    unsafe { deepseek_state_new().cast::<ModelState>() }
}

/// Parks if active and frees opaque sequence state `s`.
unsafe extern "C" fn ds_state_free(s: *mut ModelState) {
    // SAFETY: Caller hands over ownership of `s`.
    unsafe {
        park(s.cast_const());
        deepseek_state_free(s.cast::<State>());
    }
}

/// Returns byte usage of `s` (or a new state if null) at `positions`.
unsafe extern "C" fn ds_state_bytes(s: *const ModelState, positions: c_int) -> usize {
    // SAFETY: Delegates to `deepseek_state_bytes`.
    unsafe { deepseek_state_bytes(s.cast::<State>(), positions) }
}

/// Returns incremental fork bytes for copying `positions` tokens and growing to `target_positions`.
unsafe extern "C" fn ds_state_copy_bytes(
    src: *const ModelState,
    positions: c_int,
    target_positions: c_int,
) -> usize {
    // SAFETY: Delegates to `deepseek_state_copy_bytes`.
    unsafe { deepseek_state_copy_bytes(src.cast::<State>(), positions, target_positions) }
}

/// Parks `dst` if active and forks copy-on-write global KV pages from `src`.
unsafe extern "C" fn ds_state_copy(dst: *mut ModelState, src: *const ModelState, positions: c_int) {
    // SAFETY: Caller supplies distinct valid states `dst` and `src`.
    unsafe {
        park(dst.cast_const());
        deepseek_state_copy(dst.cast::<State>(), src.cast::<State>(), positions);
    }
}

/// Captures rolling state of `s` at `pos` with optional logits `lg`.
unsafe extern "C" fn ds_snapshot_take(
    s: *mut ModelState,
    pos: c_int,
    lg: *const c_float,
) -> *mut ModelSnapshot {
    // SAFETY: Delegates to `deepseek_snapshot_take`.
    unsafe { deepseek_snapshot_take(s.cast::<State>(), pos, lg).cast::<ModelSnapshot>() }
}

/// Restores full-model rolling snapshot `x` into `s`.
unsafe extern "C" fn ds_snapshot_restore(s: *mut ModelState, x: *const ModelSnapshot) {
    // SAFETY: Delegates to `deepseek_snapshot_restore`.
    unsafe {
        deepseek_snapshot_restore(s.cast::<State>(), x.cast::<Snapshot>());
    }
}

/// Frees snapshot `x` (no-op when null).
unsafe extern "C" fn ds_snapshot_free(x: *mut ModelSnapshot) {
    // SAFETY: Delegates to `deepseek_snapshot_free`.
    unsafe {
        deepseek_snapshot_free(x.cast::<Snapshot>());
    }
}

/// Returns byte size of a rolling snapshot with or without `VOCAB` logits.
unsafe extern "C" fn ds_snapshot_bytes(with_logits: c_int) -> usize {
    // SAFETY: Delegates to `deepseek_snapshot_bytes`.
    unsafe { deepseek_snapshot_bytes(with_logits) }
}

/// Returns stored logits pointer of snapshot `x`, or null.
unsafe extern "C" fn ds_snapshot_logits(x: *const ModelSnapshot) -> *const c_float {
    // SAFETY: Delegates to `deepseek_snapshot_logits`.
    unsafe { deepseek_snapshot_logits(x.cast::<Snapshot>()) }
}

/// Describes (and optionally resizes) serialized KV page regions for `s`.
unsafe extern "C" fn ds_state_regions(
    s: *mut ModelState,
    KeptPrefix(keep): KeptPrefix,
    TotalPositions(positions): TotalPositions,
    fill: c_int,
    out: *mut StateRegion,
) -> c_int {
    // SAFETY: Caller provides writable `out` array sized for `2 * KV_SOURCES.len()`.
    unsafe {
        if fill != 0 {
            park(s.cast_const());
        }
        state_regions(s.cast::<State>(), keep, positions, fill, out)
    }
}

/// Describes serialized rolling snapshot parts and metadata for `x` or live state `s`.
unsafe extern "C" fn ds_snapshot_parts(
    x: *mut ModelSnapshot,
    s: *mut ModelState,
    pos: c_int,
    out: *mut SnapshotPart,
    meta: *mut i32,
    nmeta: *mut c_int,
) -> c_int {
    // SAFETY: Caller supplies writable `out`, `meta`, and `nmeta`.
    unsafe {
        snapshot_parts(
            x.cast::<Snapshot>(),
            s.cast::<State>(),
            pos,
            out,
            meta,
            nmeta,
        )
    }
}

/// Allocates an empty whole-state snapshot matching `meta[..nmeta]`.
unsafe extern "C" fn ds_snapshot_alloc(
    meta: *const i32,
    nmeta: c_int,
    with_logits: c_int,
) -> *mut ModelSnapshot {
    // SAFETY: Delegates to `snapshot_alloc`.
    unsafe { snapshot_alloc(meta, nmeta, with_logits).cast::<ModelSnapshot>() }
}

/// Prefills `tokens[from..n]` on state `s`, discarding encoder-only captures.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn ds_prefill(
    s: *mut ModelState,
    tokens: *const c_int,
    n: c_int,
    from: c_int,
    replay: c_int,
    capture_pos: c_int,
    captured: *mut *mut ModelSnapshot,
    every: *mut c_float,
    wait: *const PassWait,
) -> *const c_float {
    // SAFETY: Fixed C-ABI `ModelOps::prefill` callback; single engine thread owns `all_logits`.
    unsafe {
        use_state(s);
        if !every.is_null() && replay != 0 && from != 0 {
            die_msg("every position's logits of a replay");
        }
        let mut x: *mut Snapshot = ptr::null_mut();
        all_logits = every;
        let lg = deepseek_prefill(
            tokens,
            n,
            from,
            replay,
            capture_pos,
            if captured.is_null() {
                ptr::null_mut()
            } else {
                &raw mut x
            },
            wait,
        );
        all_logits = ptr::null_mut();
        if !x.is_null() && deepseek_snapshot_extent(x) != LAYERS - 1 {
            deepseek_snapshot_free(x);
            x = ptr::null_mut();
        }
        if !captured.is_null() {
            *captured = x.cast::<ModelSnapshot>();
        }
        lg
    }
}

/// Decodes one token for each of `m` states, returning null if memory admission fails.
unsafe extern "C" fn ds_rows(
    states: *const *mut ModelState,
    tokens: *const c_int,
    pos: *const c_int,
    m: c_int,
) -> *const c_float {
    // SAFETY: Caller supplies `m` live states, tokens, and positions.
    unsafe {
        use_state(*states);
        if m == 1 {
            return deepseek_forward(tokens, 1, *pos);
        }
        deepseek_decode_rows(states.cast_mut().cast::<*mut State>(), tokens, pos, m)
    }
}

/// Exact expert routing supports estimating acceptance from DSpark logits.
///
/// # Safety
/// The active options must belong to this DeepSeek registration.
unsafe fn allows_draft_preview(options: &crate::model::abi::Options) -> bool {
    // SAFETY: The engine passes this registration's options.
    let ds = unsafe { options.family.deepseek };
    ds.substitute <= 0.0
}

/// Selects a block prefix by draw agreement or by conditional acceptance scores.
///
/// # Safety
/// The active pass owns all synchronized draft rows through `count`.
unsafe fn select_draft_prefix(
    count: c_int,
    choice: &crate::engine::draft_choice::DraftChoice,
    draws: Option<DraftPreview>,
) -> c_int {
    // SAFETY: Both selectors read only the active pass's completed proposal.
    unsafe {
        let selected = ptr::replace(&raw mut state::prepared_width, None);
        match (draws, selected) {
            (Some(_), Some(width)) => width.min(count),
            (Some(preview), None) => kernels::preview_prefix(count, preview, None),
            (None, _) => kernels::draft_prefix(count, choice),
        }
    }
}

/// Proposes `n` DSpark draft tokens after `token` at `pos` on state `s`.
unsafe extern "C" fn ds_draft(
    s: *mut ModelState,
    token: c_int,
    pos: c_int,
    drafts: *mut c_int,
    n: c_int,
    sampler: *mut Sampler,
) -> *const c_double {
    // SAFETY: The registered caller provides a live state, n writable token
    // IDs and a sampler valid for this call. Proposal finishes all GPU reads
    // before the host selects a prefix from the same pass's buffers.
    unsafe {
        use_state(s);
        deepseek_propose_drafts(token, pos, drafts, n);
        // An alternative must be written before returning the caller's buffer.
        // Keep only the chosen width until the verification policy consumes it.
        if !state::head_q6.obj.is_null()
            && !state::confidence_head.obj.is_null()
            && opt.routes_fd < 0
            && opt.draft > 0
            && state::ds_opt().substitute <= 0.0
            && let Some(draws) = sampler.as_ref().and_then(DraftPreview::new)
        {
            let candidates = core::slice::from_raw_parts_mut(drafts, n as usize);
            state::prepared_width = Some(kernels::preview_prefix(n, draws, Some(candidates)));
        }
        ptr::null()
    }
}

/// Verifies `m` rows starting at `pos` on state `s`, returning null on memory refusal.
unsafe extern "C" fn ds_verify(
    s: *mut ModelState,
    tokens: *const c_int,
    m: c_int,
    pos: c_int,
) -> *const c_float {
    // SAFETY: Binds `s` and admits/executes `m` verify rows through `deepseek_verify`.
    unsafe {
        use_state(s);
        deepseek_verify(tokens, m, pos)
    }
}

/// Commits `n` accepted verified tokens on state `s` starting at `pos`.
unsafe extern "C" fn ds_accept(s: *mut ModelState, tokens: *const c_int, n: c_int, pos: c_int) {
    // SAFETY: Delegates to `deepseek_accept`.
    unsafe {
        use_state(s);
        deepseek_accept(tokens, n, pos);
    }
}

/// Rebuilds the 3-token Engram history of state `s` immediately before position `pos`.
unsafe extern "C" fn ds_seek(s: *mut ModelState, tokens: *const c_int, pos: c_int) {
    // SAFETY: Delegates to `deepseek_continue_at`.
    unsafe {
        use_state(s);
        deepseek_continue_at(tokens, pos);
    }
}

/// Returns the dense backbone weight memory slot, or null before first load.
unsafe extern "C" fn ds_weight_slot() -> *mut MemorySlot {
    // SAFETY: Checks null before querying `weight_group_slot`.
    unsafe {
        if core_weights.is_null() {
            ptr::null_mut()
        } else {
            weight_group_slot(core_weights)
        }
    }
}

/// Static MoE routing geometry for the DeepSeek V4.1 Flash backbone.
pub(super) const DEEPSEEK_ROUTED_GEOMETRY: RoutedGeometry = RoutedGeometry::new(
    RoutedLayers::exact::<{ LAYERS as usize }>(),
    ActiveExpertsPerLayer::exact::<{ TOPK as usize }>(),
    ExpertsPerLayer::exact::<{ EXPERTS as usize }>(),
);

/// Populates runtime throughput, weight, and expert-cache counters into `c`.
unsafe extern "C" fn ds_counters(c: *mut ModelCounters) {
    // SAFETY: Caller supplies writable `c`; guards against unloaded `experts_store`.
    unsafe {
        let dense =
            weight_group_resident_bytes(core_weights) + weight_group_resident_bytes(vision_weights);
        *c = ModelCounters {
            decode_rows,
            prefill_rows,
            decode_seconds: decode_s,
            decode_gpu_seconds: decode_gpu_s,
            prefill_layer,
            prefill_rows_now: prefill_n,
            layers: LAYERS,
            dense_bytes: dense,
            experts: LAYERS * EXPERTS,
            ..ModelCounters::default()
        };
        (*c).set_routed_geometry(DEEPSEEK_ROUTED_GEOMETRY);
        if experts_store.is_null() {
            return;
        }
        (*c).read_expert_store(experts_store);
        (*c).required_bytes = required_bytes;
    }
}

/// Marks whether a request is currently running on the expert store (no-op before load).
unsafe extern "C" fn ds_active(running: c_int) {
    // SAFETY: Guards null before load.
    unsafe {
        if !experts_store.is_null() {
            expert_store_set_request_running(experts_store, running);
        }
    }
}

/// Returns total bytes currently held in the routed expert store, or `0` before load.
unsafe extern "C" fn ds_cache_bytes() -> u64 {
    // SAFETY: Guards null before load.
    unsafe {
        if experts_store.is_null() {
            0
        } else {
            expert_store_bytes(experts_store)
        }
    }
}

/// Writes the most recent prefill chunking, CED, and pruning plan into `p`.
unsafe extern "C" fn ds_plan(p: *mut ModelPlan) {
    // SAFETY: Caller supplies writable `p`.
    unsafe {
        let f = deepseek_last_forward_info();
        *p = ModelPlan {
            chunks: f.chunks,
            tokens: f.tokens,
            decoder_tokens: f.decoder_tokens,
            ced_applied: f.ced_applied,
            prune_applied: f.prune_applied,
            prefix_tokens: f.prefix_tokens,
        };
    }
}

/// Writes a formatted byte slice to C `FILE *` stream `out`.
unsafe fn write_stream(out: *mut libc::FILE, text: &str) {
    let bytes = text.as_bytes();
    // SAFETY: Caller supplies a valid open `FILE *`.
    unsafe {
        let _ = libc::fwrite(bytes.as_ptr().cast::<c_void>(), 1, bytes.len(), out);
    }
}

/// Prints the CLI prefill plan (`at == 0`) or decode/workspace/phase report (`at != 0`).
unsafe extern "C" fn ds_report(out: *mut libc::FILE, at: c_int, tokens: c_int) {
    // SAFETY: Single engine thread updates baseline report statics and writes to `out`.
    unsafe {
        let ph = (&raw const phase_s).cast::<c_double>();
        let ph0 = (&raw mut REPORT_PHASE0).cast::<c_double>();
        if at == 0 {
            let f = deepseek_last_forward_info();
            let line = format!(
                "{{\"prefill_prune\":{{\"applied\":{},\"tokens\":{},\"decoder_tokens\":{},\"decoder_row_layers\":{},\"chunks\":{},\"prefix_tokens\":{}}}}}\n",
                if f.prune_applied != 0 {
                    "true"
                } else {
                    "false"
                },
                f.tokens,
                f.decoder_tokens,
                f.decoder_row_layers,
                f.chunks,
                f.prefix_tokens
            );
            write_stream(out, &line);
            REPORT_ROWS0 = decode_rows;
            REPORT_UNIQUE0 = decode_stats.row_unique;
            REPORT_WORKSPACE = deepseek_workspace_bytes();
            ptr::copy_nonoverlapping(ph, ph0, PHASE_BUCKETS);
            REPORT_GAP0 = gpu_times(gpu).idle_seconds;
            return;
        }
        let computed = decode_rows - REPORT_ROWS0;
        let selected = computed * (LAYERS as u64) * (TOPK as u64);
        let unique = decode_stats.row_unique - REPORT_UNIQUE0;
        let line1 = format!(
            "{{\"decode_experts\":{{\"computed_rows\":{computed},\"selected\":{selected},\"unique_layer_requests\":{unique}}}}}\n"
        );
        let ws0 = REPORT_WORKSPACE;
        let gap0 = REPORT_GAP0;
        let line2 = format!(
            "{{\"workspace\":{{\"resizable_after_prefill_bytes\":{ws0},\"resizable_after_decode_bytes\":{}}}}}\n",
            deepseek_workspace_bytes()
        );
        let per = if tokens != 0 {
            1e3 / f64::from(tokens)
        } else {
            0.0
        };
        let line3 = format!(
            "decode per token (ms): rows {:.1}, waits {:.1}, loads {:.1}, prefetch {:.1}, encode {:.1}, adapt {:.1}, drafting {:.1}; GPU idle between command buffers {:.1}\n",
            (*ph - *ph0) * per,
            (*ph.add(1) - *ph0.add(1)) * per,
            (*ph.add(2) - *ph0.add(2)) * per,
            (*ph.add(3) - *ph0.add(3)) * per,
            (*ph.add(4) - *ph0.add(4)) * per,
            (*ph.add(5) - *ph0.add(5)) * per,
            (*ph.add(6) - *ph0.add(6)) * per,
            (gpu_times(gpu).idle_seconds - gap0) * per
        );
        write_stream(out, &line1);
        write_stream(out, &line2);
        write_stream(out, &line3);
    }
}

/// Renders one CLI DeepSeek chat turn with raw `0xff` media markers into `text[..cap]`.
unsafe extern "C" fn ds_chat(
    text: *mut c_char,
    cap: usize,
    prompt: *const c_char,
    images: c_int,
    think: c_int,
) {
    if cap == 0 || text.is_null() {
        return;
    }
    // SAFETY: Caller provides NUL-terminated `prompt` and `cap` writable bytes at `text`.
    let prompt_bytes = unsafe { CStr::from_ptr(prompt).to_bytes() };
    let img_count = images.clamp(0, CHAT_MAX_IMAGES) as usize;
    let mut out = Vec::with_capacity(prompt_bytes.len() + img_count * 3 + 256);
    if think != 0 {
        let prefix = format!(
            "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}System\u{ff5c}>Reasoning Effort: {think} (range 1-100, the higher the value, the more thorough the reasoning)\n\n<\u{ff5c}User\u{ff5c}>"
        );
        out.extend_from_slice(prefix.as_bytes());
    } else {
        out.extend_from_slice(
            "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}>".as_bytes(),
        );
    }
    for _ in 0..img_count {
        out.push(MEDIA_MARK_BYTE);
        out.extend_from_slice(b"\n\n");
    }
    out.extend_from_slice(prompt_bytes);
    if think != 0 {
        out.extend_from_slice("<\u{ff5c}Assistant\u{ff5c}><think>".as_bytes());
    } else {
        out.extend_from_slice("<\u{ff5c}Assistant\u{ff5c}></think>".as_bytes());
    }
    let copy_len = out.len().min(cap - 1);
    // SAFETY: `text` has `cap` writable bytes and `copy_len < cap`.
    unsafe {
        ptr::copy_nonoverlapping(out.as_ptr(), text.cast::<u8>(), copy_len);
        *text.add(copy_len) = 0;
    }
}

/// Updates the count of peer cooperative passes sharing the GPU.
unsafe extern "C" fn ds_set_other_passes(passes: c_int) {
    // SAFETY: Single engine thread updates `other_passes` and notifies `experts_store`.
    unsafe {
        other_passes = passes;
        if !experts_store.is_null() {
            expert_store_set_other_passes(experts_store, passes);
        }
    }
}

/// Decodes and preprocesses raw image bytes into `im`.
unsafe extern "C" fn ds_prepare_image(
    _dir: *const c_char,
    im: *mut Media,
    data: *const c_void,
    len: usize,
    error: *mut *const c_char,
) -> c_int {
    // SAFETY: Delegates to `image_open`.
    unsafe { image_open(im, data, len, error) }
}

/// Exported C-ABI operations table registered for DeepSeek V4.1 checkpoints.
#[allow(non_upper_case_globals)]
pub static deepseek_ops: ModelOps = ModelOps {
    family: c"DeepSeek V4.1".as_ptr(),
    model_types: DS_TYPES.as_ptr().cast::<*const c_char>(),
    media_token: c"<\u{ff5c}deepseek_image\u{ff5c}>".as_ptr(),
    max_drafts: BLOCK,
    supports_fp8_kv: false,
    load: Some(engine_load_moe::<DeepSeekModel>()),
    dense_weight_slot: Some(ds_weight_slot),
    is_loaded: Some(engine_is_loaded_moe::<DeepSeekModel>()),
    set_request_running: Some(ds_active),
    read_counters: Some(ds_counters),
    expert_store_bytes: Some(ds_cache_bytes),
    read_last_plan: Some(ds_plan),
    vocab_size: Some(ds_vocab),
    max_rows: Some(ds_max_rows),
    max_verify: Some(ds_max_verify),
    drafts_per_pass: Some(ds_draft_block),
    rewind_margin: Some(ds_rewind),
    is_stop_token: Some(ds_stop),
    state_new: Some(ds_state_new),
    state_free: Some(ds_state_free),
    state_bytes: Some(ds_state_bytes),
    state_copy_bytes: Some(ds_state_copy_bytes),
    state_copy: Some(ds_state_copy),
    snapshot_take: Some(ds_snapshot_take),
    snapshot_restore: Some(ds_snapshot_restore),
    snapshot_free: Some(ds_snapshot_free),
    snapshot_bytes: Some(ds_snapshot_bytes),
    snapshot_logits: Some(ds_snapshot_logits),
    state_version: STATE_VERSION,
    write_state_regions: Some(ds_state_regions),
    write_snapshot_parts: Some(ds_snapshot_parts),
    snapshot_new_empty: Some(ds_snapshot_alloc),
    prefill: Some(ds_prefill),
    replay_rows: Some(deepseek_replay_rows),
    replay_start: Some(deepseek_replay_start),
    decode_rows: Some(ds_rows),
    decide: None,
    generate_image: None,
    read_image_limits: None,
    fit_image_size: None,
    generate_video: None,
    read_video_limits: None,
    propose_drafts: Some(crate::model::abi::DraftHead {
        propose: ds_draft,
        schedule: crate::model::abi::DraftSchedule::Streamed {
            allows_preview: allows_draft_preview,
            select: select_draft_prefix,
        },
    }),
    verify: Some(ds_verify),
    accept: Some(ds_accept),
    set_history: Some(ds_seek),
    run_idle_work: Some(engine_idle_moe::<DeepSeekModel>()),
    print_report: Some(ds_report),
    prepare_media: Some(ds_prepare_image),
    encode_media: Some(deepseek_encode_image),
    set_prefill_media: Some(deepseek_set_prefill_images),
    can_align_audio: None,
    align_audio: None,
    read_routes: Some(deepseek_read_routes),
    routed_geometry: Some(DEEPSEEK_ROUTED_GEOMETRY),
    render_chat_turn: Some(ds_chat),
    run_bench: Some(deepseek_run_bench),
    pass_new: Some(deepseek_pass_new),
    pass_begin: Some(deepseek_pass_begin),
    pass_end: Some(deepseek_pass_end),
    set_other_passes: Some(ds_set_other_passes),
    set_turn_budget: None,
    pass_release: Some(deepseek_pass_release),
};
