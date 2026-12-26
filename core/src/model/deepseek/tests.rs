//! Unit tests for the DeepSeek V4.1 Flash pure-Rust port.
//!
//! Covers streaming and zero-sync decode paths, candidate-mask offset tracking across
//! decoder compaction, reference activation codecs, copy-on-write state forking and
//! snapshot restore, wide verification dispatch splitting, workspace growth/shrinking
//! with cooperative passes, `ds_chat` formatting, and `DeepSeekModel` trait bounds.

use core::ffi::{CStr, c_char, c_double, c_int, c_void};
use core::mem::{MaybeUninit, size_of};
use core::ptr;
use std::sync::Mutex;

use crate::engine::expert_store::{
    EXPERT_STORE_PARTS, ExpertPlace, ExpertStore, ExpertStoreCounts,
};
use crate::engine::kv_pages::{
    KvPageTable, kv_page_table_free, kv_page_table_init, kv_page_table_prepare_write,
};
use crate::engine::pass::{
    PASS_WAIT_GPU, PASS_WAIT_OTHER, Pass, PassWait, pass_free, pass_has_notify, pass_new,
    pass_resume, pass_set_variables, pass_wait, pass_waiting_for,
};
use crate::engine::tokenizer::MEDIA_MARK_BYTE;
use crate::gpu::{Buf, Gpu, GpuClockKeeper, GpuCommandBuffer, GpuEvent};
use crate::memory::{
    MemoryAccount, MemoryKind, MemorySlot, memory_account_init, memory_new, memory_slot_init,
    memory_slot_remove,
};
use crate::model::abi::ModelState;
use crate::platform::threads::ThreadsPriority;
use crate::traits::{CausalLmModel, ModelFamily, MoeModel, SpeculativeModel};

use super::engram::Engram;
use super::kernels::{
    LinearHcPostArgs, RoutedRowsArgs, attend_rows, attention, engram_read, linear_hc_post,
    products, routed_rows, step_rows,
};
use super::ops::{self, HookGuard, TestHooks};
use super::state::{
    ATGT, CAND, D, EC, ES, ETAB, FAST_RT, GPR, H1, HS, INDIRECT, K_attend_scores,
    K_attend_scores_batch, K_attn_out, K_attn_out_batch, K_copy_rows, K_hc_post, K_index_score,
    K_index_topk, K_kv_window, K_kv_window_batch, K_mm_bf16, K_mv_fp8, K_mv_fp8_3,
    K_mv_fp8_hc_post, K_mvm_bf16, K_mvm_fp8, K_mvm_fp8_hc_post, KWTGT, L, LAYER_ADDRS, MA, MF, O,
    OA, PARTS, PC, PT, Q, RT, SHG, SHU, WIDE_COUNT, WIDE_FP8, XB, XQ, active, all_logits,
    base_state, begin_ds_cmd, bind, bound, bounded, bounded_first, cand_words, ced_active,
    ced_compact, ced_first, comp_row_bytes, decode_gpu_s, decode_rows, decode_s, decode_stats,
    deepseek_pass_begin, deepseek_pass_end, deepseek_pass_new, deepseek_pass_release,
    deepseek_set_state_in_use, deepseek_snapshot_free, deepseek_snapshot_restore,
    deepseek_snapshot_take, deepseek_state_bytes, deepseek_state_copy, deepseek_state_copy_bytes,
    deepseek_state_free, deepseek_state_new, ds_kv_backend, ds_kv_layout, end_token, event,
    experts_store, forward_info, gk, head, head_q6, held, held_layers, held_release, history,
    key_row_bytes, kv_page_bytes, last_committed, layer_addr_gen, layer_ptr, logits, model_commit,
    model_sync, model_wait_signal, ngram, nrows, opt, other_passes, outer_work_demand, parked,
    pass_own_vars, pass_request_buffer_ptrs, pass_work_demand_cap, pass_work_demand_count,
    pass_work_demands, pass_work_rows, pending_rows, phase_s, prefill_chunk, prefill_layer,
    prefill_n, prefill_prune_active, prefill_prune_end, prefill_rows, prefill_stats,
    prefix_capture, prompt_pass, read_wait_per_read, remember_state_layout, replay_first,
    replay_keep, replay_margin, replaying, request_capacity, request_rows, ring_rows, route_steps,
    row_pos, row_state, saved_bytes, sc_rows, state_compressors, state_drafts, state_prepare_write,
    state_rings, state_slot, step_layer_fast, taken, verify_history, verifying, work_buffer_ptrs,
    work_capacity, work_rows, work_slot,
};
use super::types::{
    AHEAD, AttTarget, BATCH_ROWS, BLOCK, CACHE_LAYERS, CHUNK, DIM, DRAFTS, DS_KV_PAGE_TOKENS,
    DeepSeekForwardInfo, EMPTY_BUF, ENGRAM_ROWS, ETAB_STRIDE, EXPERTS, FEW, GgKernels, HC,
    HEAD_DIM, HEADS, HeldExperts, IDX_DIM, INFLIGHT, INTER, KERNEL_ROWS, KvWinTarget, LAYERS,
    Layer, LayerExpertAddr, Lin, MB, OGROUPS, ORANK, PREDICT, PrefixCapture, Prod, QRANK, REWIND,
    STREAM_BYTES, State, TOPK, VERIFY_DRAFTS, VOCAB, WINDOW, empty_cmd, empty_memory_slot,
    empty_options,
};
use super::{DeepSeekModel, deepseek_ops, ds_chat, ds_state_free};

/// Serializes unit tests that mutate process-global DeepSeek engine state.
static MODEL_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Asserts equality by value so `static mut` places never form shared references in Rust 2024.
#[track_caller]
fn check_eq<T: PartialEq + core::fmt::Debug>(left: T, right: T) {
    assert_eq!(left, right);
}

/// Asserts equality by value with a failure message without borrowing `static mut` places.
#[track_caller]
fn check_eq_msg<T: PartialEq + core::fmt::Debug>(left: T, right: T, msg: &str) {
    assert_eq!(left, right, "{msg}");
}

/// Resets shared global engine state to deterministic zeroes before and after each test.
unsafe fn reset_model_globals() {
    // SAFETY: Caller holds `MODEL_TEST_LOCK` and has already released all stand-in allocations.
    unsafe {
        if !pass_work_demands.is_null() {
            libc::free(pass_work_demands.cast::<c_void>());
            pass_work_demands = ptr::null_mut();
        }
        pass_work_demand_count = 0;
        pass_work_demand_cap = 0;
        outer_work_demand = 0;
        request_rows = 0;
        work_rows = 0;
        pass_work_rows = 0;
        prefill_chunk = CHUNK;
        other_passes = 0;
        read_wait_per_read = 0.0;
        event = ptr::null_mut();
        last_committed = 0;
        opt = empty_options();
        verifying = 0;
        prompt_pass = 0;
        prefill_prune_active = 0;
        prefill_prune_end = 0;
        ced_first = 0;
        ced_active = 0;
        ced_compact = 0;
        forward_info = DeepSeekForwardInfo::zeroed();
        bounded = 0;
        replaying = 0;
        bounded_first = 0;
        replay_keep = 0;
        replay_first = [0; LAYERS as usize];
        active = ptr::null_mut();
        bound = ptr::null();
        history = ptr::null_mut();
        verify_history = [0; 3];
        parked = State::zeroed();
        prefix_capture = PrefixCapture::inactive();
        all_logits = ptr::null_mut();
        nrows = 0;
        row_state = [ptr::null_mut(); FEW as usize];
        row_pos = [0; FEW as usize];
        held = HeldExperts::zeroed();
        held_layers = 0;
        step_layer_fast = [0; LAYERS as usize];
        layer_addr_gen = [0; CACHE_LAYERS as usize];
        route_steps = 0;
        taken = 0;
        state_rings = [0; LAYERS as usize];
        state_compressors = [0; LAYERS as usize];
        state_drafts = [0; DRAFTS as usize];
        kv_page_bytes = 0;
        end_token = -1;
        sc_rows = 0;
        cand_words = 0;
        work_slot = ptr::null_mut();
        state_slot = empty_memory_slot();
        ngram = Engram::zeroed();
        head = Lin::zeroed();
        head_q6 = EMPTY_BUF;
        super::state::prepared_width = None;
        decode_stats = ExpertStoreCounts::ZERO;
        prefill_stats = ExpertStoreCounts::ZERO;
        decode_rows = 0;
        prefill_rows = 0;
        decode_gpu_s = 0.0;
        decode_s = 0.0;
        prefill_layer = 0;
        prefill_n = 0;
        phase_s = [0.0; 7];
        L = [Layer::zeroed(); LAYERS as usize];
        D = [Layer::zeroed(); DRAFTS as usize];
        gk = [GgKernels::zeroed(); LAYERS as usize];
        for b in pass_request_buffer_ptrs() {
            *b = EMPTY_BUF;
        }
        for b in work_buffer_ptrs() {
            *b = EMPTY_BUF;
        }
        ETAB = EMPTY_BUF;
        FAST_RT = EMPTY_BUF;
        LAYER_ADDRS = EMPTY_BUF;
        INDIRECT = EMPTY_BUF;
        ATGT = EMPTY_BUF;
        KWTGT = EMPTY_BUF;
        PC = EMPTY_BUF;
        PT = EMPTY_BUF;
        GPR = EMPTY_BUF;
        logits = EMPTY_BUF;
        PARTS = EMPTY_BUF;
        K_kv_window = 0;
        K_kv_window_batch = 0;
        K_attend_scores = 0;
        K_attend_scores_batch = 0;
        K_attn_out = 0;
        K_attn_out_batch = 0;
        K_mv_fp8 = 0;
        K_mv_fp8_3 = 0;
        K_copy_rows = 0;
        K_hc_post = 0;
        K_mvm_fp8 = 0;
        WIDE_FP8 = [[0; 2]; WIDE_COUNT];
        K_mvm_bf16 = 0;
        K_mm_bf16 = 0;
        K_mv_fp8_hc_post = 0;
        K_mvm_fp8_hc_post = 0;
        K_index_score = 0;
        K_index_topk = 0;
    }
}

/// Stand-in for `gpu_set_resident` (no-op on host unit tests).
unsafe fn noop_set_resident(_b: *const Buf, _resident: c_int) {}

/// Stand-in for `gpu_commit_residency` (no-op on host unit tests).
unsafe fn noop_commit_residency(_g: *mut Gpu) {}

/// Stand-in for `gpu_parallel_begin` and `gpu_parallel_end` when balance is unchecked.
unsafe fn noop_parallel(_c: *mut GpuCommandBuffer) {}

/// Stand-in for `gpu_run_kernel` when dispatch coordinates are unchecked.
unsafe fn noop_run_kernel(
    _c: *mut GpuCommandBuffer,
    _gx: u32,
    _gy: u32,
    _gz: u32,
    _tx: u32,
    _ty: u32,
    _tz: u32,
) {
}

// =========================================================================
// 1. Decode path control flow (`tests/unit/deepseek_decode_path.c`)
// =========================================================================

/// Counters and dummy buffers tracked by the decode-path host stand-in.
struct DecodeHarness {
    /// Currently live host stand-in buffer bytes.
    live_bytes: usize,
    /// Monotonic simulated command buffer sequence number.
    cmd_seq: u64,
    /// Monotonic simulated GPU shared-event sequence number.
    sig_seq: u64,
    /// Total committed command buffers.
    commits: c_int,
    /// Total `expert_store_age_and_resize` invocations.
    age_calls: c_int,
    /// Commit count observed when `expert_store_age_and_resize` ran.
    commits_at_age: c_int,
    /// Commit count observed when `expert_store_cancel_read_aheads` ran.
    commits_at_cancel: c_int,
    /// Return value of `expert_store_is_ready`.
    is_ready_val: c_int,
    /// Count of concurrent encoder begin calls.
    concurrent_begins: c_int,
    /// Count of `gpu_parallel_begin` calls.
    parallel_begins: c_int,
    /// Simulated `expert_store_slot_count`.
    slot_count: c_int,
    /// Simulated `expert_store_mapped_count`.
    mapped_count: c_int,
    /// Return value of `expert_store_layer_is_reachable`.
    layers_reachable: c_int,
    /// Total `expert_store_layer_is_reachable` calls.
    reachable_calls: c_int,
    /// Per-kernel selection histogram for tracked IDs `1..16`.
    kernel_hits: [c_int; 16],
    /// Count of `ops::xmalloc` allocations performed by model code.
    xmalloc_calls: c_int,
    /// Most recent priority passed to `ops::threads_async`.
    last_async_priority: ThreadsPriority,
    /// Mutable store counter block returned by `expert_store_counts`.
    es_counts: ExpertStoreCounts,
    /// Non-null dummy buffer returned by `expert_store_get_buffer`.
    dummy_buf: Buf,
    /// Zero-filled router bias buffer attached to every layer.
    bias_buf: Buf,
}

impl DecodeHarness {
    /// Returns a zeroed harness with `is_ready_val = 1`.
    const fn new() -> Self {
        Self {
            live_bytes: 0,
            cmd_seq: 0,
            sig_seq: 0,
            commits: 0,
            age_calls: 0,
            commits_at_age: 0,
            commits_at_cancel: 0,
            is_ready_val: 1,
            concurrent_begins: 0,
            parallel_begins: 0,
            slot_count: 0,
            mapped_count: 0,
            layers_reachable: 0,
            reachable_calls: 0,
            kernel_hits: [0; 16],
            xmalloc_calls: 0,
            last_async_priority: ThreadsPriority::Initiated,
            es_counts: ExpertStoreCounts::ZERO,
            dummy_buf: EMPTY_BUF,
            bias_buf: EMPTY_BUF,
        }
    }
}

/// Global instrumentation record guarded by [`MODEL_TEST_LOCK`].
static mut DEC: DecodeHarness = DecodeHarness::new();

/// Allocates a host-backed buffer for the decode-path test without incrementing `xmalloc_calls`.
unsafe fn dec_alloc(n: usize) -> Buf {
    let bytes = if n != 0 { n } else { 1 };
    // SAFETY: Protected by `MODEL_TEST_LOCK`; freed by `dec_free`.
    unsafe {
        let p = ops::raw_xmalloc(bytes).cast::<u8>();
        ptr::write_bytes(p, 0, bytes);
        DEC.live_bytes += bytes;
        Buf {
            gpu: ptr::null_mut(),
            obj: p.cast::<c_void>(),
            ptr: p,
            size: bytes,
            off: 0,
            address: p as usize as u64,
            memory: ptr::null_mut(),
            allocated: 0,
        }
    }
}

/// Releases a host-backed buffer allocated by [`dec_alloc`].
unsafe fn dec_free(b: *mut Buf) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        if (*b).obj.is_null() {
            return;
        }
        DEC.live_bytes -= (*b).size;
        libc::free((*b).obj);
        *b = EMPTY_BUF;
    }
}

/// Hook for `gpu_alloc` / `gpu_try_alloc_required`.
unsafe fn dec_gpu_alloc(_g: *mut Gpu, _s: *mut MemorySlot, n: usize) -> Buf {
    // SAFETY: Delegates to `dec_alloc`.
    unsafe { dec_alloc(n) }
}

/// Hook for `gpu_begin` / `gpu_begin_detached`.
unsafe fn dec_begin(g: *mut Gpu) -> GpuCommandBuffer {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        DEC.cmd_seq += 1;
        GpuCommandBuffer {
            gpu: g,
            buffer: ptr::without_provenance_mut(1),
            number: DEC.cmd_seq,
            ..empty_cmd()
        }
    }
}

/// Hook for `gpu_begin_concurrent` / `gpu_begin_detached_concurrent`.
unsafe fn dec_begin_concurrent(g: *mut Gpu) -> GpuCommandBuffer {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        DEC.concurrent_begins += 1;
        DEC.cmd_seq += 1;
        GpuCommandBuffer {
            gpu: g,
            buffer: ptr::without_provenance_mut(1),
            number: DEC.cmd_seq,
            concurrent: 1,
            ..empty_cmd()
        }
    }
}

/// Hook for `gpu_parallel_begin`.
unsafe fn dec_parallel_begin(c: *mut GpuCommandBuffer) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        (*c).parallel_depth += 1;
        DEC.parallel_begins += 1;
    }
}

/// Hook for `gpu_parallel_end`.
unsafe fn dec_parallel_end(c: *mut GpuCommandBuffer) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        assert!(
            (*c).parallel_depth > 0,
            "gpu_parallel_end matches an open group"
        );
        (*c).parallel_depth -= 1;
    }
}

/// Hook for `gpu_commit`.
unsafe fn dec_commit(c: *mut GpuCommandBuffer) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        DEC.commits += 1;
        (*c).buffer = ptr::null_mut();
    }
}

/// Hook for `gpu_select_kernel`.
unsafe fn dec_select_kernel(_c: *mut GpuCommandBuffer, k: c_int) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        if k > 0 && (k as usize) < 16 {
            DEC.kernel_hits[k as usize] += 1;
        }
    }
}

/// Hook for `gpu_bind_buffer`.
unsafe fn dec_bind_buffer(_c: *mut GpuCommandBuffer, _i: c_int, _b: *const Buf, _o: usize) {}

/// Hook for `gpu_copy_bytes`.
unsafe fn dec_copy_bytes(_c: *mut GpuCommandBuffer, _i: c_int, _p: *const c_void, _n: usize) {}

/// Hook for `gpu_run_kernel_indirect`.
unsafe fn dec_run_indirect(
    _c: *mut GpuCommandBuffer,
    _ind: *const Buf,
    _o: usize,
    _tx: u32,
    _ty: u32,
    _tz: u32,
) {
}

/// Hook for `gpu_declare_read`.
unsafe fn dec_declare_read(_c: *mut GpuCommandBuffer, _b: *const Buf) {}

/// Hook for `gpu_signal`.
unsafe fn dec_signal(_c: *mut GpuCommandBuffer, _ev: *mut GpuEvent) -> u64 {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        DEC.sig_seq += 1;
        DEC.sig_seq
    }
}

/// No-op GPU void hook (`sync`, `check_finished`).
unsafe fn dec_gpu_void(_g: *mut Gpu) {}

/// No-op `gpu_wait_signal`.
unsafe fn dec_wait_signal(_ev: *mut GpuEvent, _v: u64) {}

/// No-op `gpu_keep_clock_up`.
unsafe fn dec_keep_clock(_k: *mut GpuClockKeeper, _s: c_double) {}

/// Always-ready `gpu_has_finished`.
unsafe fn dec_has_finished(_g: *mut Gpu, _n: u64) -> c_int {
    1
}

/// Always-ready `gpu_has_signaled`.
unsafe fn dec_has_signaled(_ev: *mut GpuEvent, _v: u64) -> c_int {
    1
}

/// Null `gpu_event_new`.
unsafe fn dec_event_new(_g: *mut Gpu) -> *mut GpuEvent {
    ptr::null_mut()
}

/// No-op `gpu_event_free`.
unsafe fn dec_event_free(_ev: *mut GpuEvent) {}

/// Reports no KV page sync needed so host tests require no KV pages.
unsafe fn dec_kv_needs_sync(_t: *const KvPageTable, _p: c_int, _c: c_int) -> c_int {
    0
}

/// No-op `io_read_rows`.
unsafe fn dec_io_read(
    _fd: c_int,
    _off: u64,
    _rb: u32,
    _rows: *const i64,
    _n: c_int,
    _dst: *mut u8,
) {
}

/// Runs async tasks synchronously on the test thread and records the priority.
unsafe fn dec_threads_async(
    _g: *mut crate::engine::pass::ThreadsGroup,
    p: ThreadsPriority,
    ctx: *mut c_void,
    func: extern "C" fn(*mut c_void),
) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        DEC.last_async_priority = p;
    }
    func(ctx);
}

/// Counts heap allocations made by model code via `ops::xmalloc`.
unsafe fn dec_xmalloc(n: usize) -> *mut c_void {
    // SAFETY: Protected by `MODEL_TEST_LOCK`; delegates to real unhooked allocator.
    unsafe {
        DEC.xmalloc_calls += 1;
        ops::raw_xmalloc(n)
    }
}

/// Records commit count when `expert_store_age_and_resize` executes.
unsafe fn dec_age_and_resize(_st: *mut ExpertStore) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        DEC.commits_at_age = DEC.commits;
        DEC.age_calls += 1;
    }
}

/// Returns simulated slot count.
unsafe fn dec_slot_count(_st: *mut ExpertStore) -> c_int {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe { DEC.slot_count }
}

/// Returns simulated mapped slot count.
unsafe fn dec_mapped_count(_st: *mut ExpertStore) -> c_int {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe { DEC.mapped_count }
}

/// Records reachability probe and returns simulated reachability flag.
unsafe fn dec_layer_reachable(_st: *mut ExpertStore, _l: c_int, generation: *mut u64) -> c_int {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        DEC.reachable_calls += 1;
        *generation = 1;
        DEC.layers_reachable
    }
}

/// Returns mutable pointer to simulated store counters.
unsafe fn dec_counts(_st: *mut ExpertStore) -> *mut ExpertStoreCounts {
    // SAFETY: Tests hold `MODEL_TEST_LOCK` and inspect simulated store counters exclusively.
    unsafe { &raw mut DEC.es_counts }
}

/// Reports every expert resident in memory.
unsafe fn dec_locate(_st: *mut ExpertStore, _l: c_int, _e: c_int) -> ExpertPlace {
    ExpertPlace::InMemory
}

/// Reports zero queued demand reads on hold.
unsafe fn dec_hold(_st: *mut ExpertStore, _l: c_int, _e: *const c_int, _n: c_int) -> c_int {
    0
}

/// No-op expert list hook.
unsafe fn dec_es_list(_st: *mut ExpertStore, _l: c_int, _e: *const c_int, _n: c_int) {}

/// No-op expert layer hook.
unsafe fn dec_es_layer(_st: *mut ExpertStore, _l: c_int) {}

/// Records commit count when `expert_store_cancel_read_aheads` executes.
unsafe fn dec_cancel_ahead(_st: *mut ExpertStore, _l: c_int, _k: *const c_int, _n: c_int) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        DEC.commits_at_cancel = DEC.commits;
    }
}

/// No-op `expert_store_read_ahead`.
unsafe fn dec_read_ahead(_st: *mut ExpertStore, _l: c_int, _e: *const c_int, _n: c_int, _i: c_int) {
}

/// An exact prompt prefetches leading choices and repeated lower-ranked choices.
/// Approximate execution and decoding retain their full candidate lists.
#[test]
fn prompt_read_ahead_requires_support_for_lower_ranks() {
    use super::kernels::read_ahead_rows;

    /// Captured expert IDs for each call to the store.
    static CALLS: Mutex<Vec<Vec<c_int>>> = Mutex::new(Vec::new());

    /// Copies the list before the scheduler releases its scratch space.
    unsafe fn record(_: *mut ExpertStore, _: c_int, ids: *const c_int, count: c_int, _: c_int) {
        // SAFETY: The scheduler provides a live list of exactly count IDs.
        let items = unsafe { core::slice::from_raw_parts(ids, count as usize) };
        CALLS.lock().unwrap().push(items.to_vec());
    }

    let mut rows = [[-1; PREDICT as usize]; 2];
    // Expert 2 appears in both rows. The single votes for 3 and 5 are weak.
    rows[0][..3].copy_from_slice(&[1, 2, 3]);
    rows[1][..3].copy_from_slice(&[4, 5, 2]);
    let hooks = TestHooks {
        es_read_ahead: Some(record),
        ..TestHooks::default()
    };
    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: The lock protects the model globals. The rows and hooks outlive all calls.
    unsafe {
        reset_model_globals();
        let _guard = HookGuard::install(&hooks);
        for (prompt, substitute) in [(1, 0.0), (1, 0.5), (0, 0.0)] {
            prompt_pass = prompt;
            opt.family.deepseek.substitute = substitute;
            read_ahead_rows(rows.len() as c_int, 0, rows.as_ptr().cast(), 3, INFLIGHT);
        }
        reset_model_globals();
    }
    let got = core::mem::take(&mut *CALLS.lock().unwrap());
    assert_eq!(
        got,
        [vec![1, 2, 4], vec![1, 2, 3, 4, 5], vec![1, 2, 3, 4, 5]]
    );
}

/// Returns simulated `expert_store_is_ready`.
unsafe fn dec_is_ready(_st: *mut ExpertStore, _l: c_int, _e: c_int) -> c_int {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe { DEC.is_ready_val }
}

/// Returns dummy buffer with zeroed span offsets.
unsafe fn dec_get_buffer(
    _st: *mut ExpertStore,
    _l: c_int,
    _e: c_int,
    at: *mut u32,
    fresh: *mut c_int,
) -> *const Buf {
    // SAFETY: Caller supplies `EXPERT_STORE_PARTS` writable offsets and `fresh`.
    unsafe {
        ptr::write_bytes(at, 0, EXPERT_STORE_PARTS);
        *fresh = 0;
        &raw const DEC.dummy_buf
    }
}

/// No-op `expert_store_resize_when_idle`.
unsafe fn dec_es_void(_st: *mut ExpertStore) {}

/// Verifies streaming decode commit order, reachability scans, zero-sync fast path,
/// direct vs batched multi-state attention, Engram priority/allocations, ratio-2 fusion,
/// fused `hc_post`, early ready-expert commits, and concurrent encoder selection.
#[test]
fn deepseek_decode_path() {
    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hooks = TestHooks {
        gpu_alloc: Some(dec_gpu_alloc),
        gpu_try_alloc_required: Some(dec_gpu_alloc),
        gpu_free: Some(dec_free),
        gpu_mark_to_free: Some(dec_free),
        gpu_set_resident: Some(noop_set_resident),
        gpu_commit_residency: Some(noop_commit_residency),
        gpu_begin: Some(dec_begin),
        gpu_begin_detached: Some(dec_begin),
        gpu_begin_concurrent: Some(dec_begin_concurrent),
        gpu_begin_detached_concurrent: Some(dec_begin_concurrent),
        gpu_parallel_begin: Some(dec_parallel_begin),
        gpu_parallel_end: Some(dec_parallel_end),
        gpu_commit: Some(dec_commit),
        gpu_select_kernel: Some(dec_select_kernel),
        gpu_bind_buffer: Some(dec_bind_buffer),
        gpu_copy_bytes: Some(dec_copy_bytes),
        gpu_run_kernel: Some(noop_run_kernel),
        gpu_run_kernel_indirect: Some(dec_run_indirect),
        gpu_declare_read: Some(dec_declare_read),
        gpu_signal: Some(dec_signal),
        gpu_sync: Some(dec_gpu_void),
        gpu_check_finished: Some(dec_gpu_void),
        gpu_wait_signal: Some(dec_wait_signal),
        gpu_keep_clock_up: Some(dec_keep_clock),
        gpu_has_finished: Some(dec_has_finished),
        gpu_has_signaled: Some(dec_has_signaled),
        gpu_event_new: Some(dec_event_new),
        gpu_event_free: Some(dec_event_free),
        kv_needs_sync: Some(dec_kv_needs_sync),
        io_read_rows: Some(dec_io_read),
        threads_async: Some(dec_threads_async),
        xmalloc: Some(dec_xmalloc),
        es_age_and_resize: Some(dec_age_and_resize),
        es_slot_count: Some(dec_slot_count),
        es_mapped_count: Some(dec_mapped_count),
        es_layer_is_reachable: Some(dec_layer_reachable),
        es_counts: Some(dec_counts),
        es_locate: Some(dec_locate),
        es_hold: Some(dec_hold),
        es_release: Some(dec_es_list),
        es_hold_layer: Some(dec_es_layer),
        es_release_layer: Some(dec_es_layer),
        es_cancel_read_aheads: Some(dec_cancel_ahead),
        es_unprotect_read_aheads: Some(dec_es_layer),
        es_credit_near_misses: Some(dec_es_list),
        es_read_ahead: Some(dec_read_ahead),
        es_is_ready: Some(dec_is_ready),
        es_wait_for_reads: Some(dec_es_list),
        es_get_buffer: Some(dec_get_buffer),
        es_count_use: Some(dec_es_list),
        es_resize_when_idle: Some(dec_es_void),
        es_set_prompt_layer: Some(dec_es_layer),
        ..TestHooks::default()
    };

    // SAFETY: Serialized by `MODEL_TEST_LOCK`; hooks outlive all engine calls in this scope.
    unsafe {
        reset_model_globals();
        DEC = DecodeHarness::new();
        let _guard = HookGuard::install(&hooks);

        let mut st = State::zeroed();
        let mut map_buf = [0i32, 1, 2, 3];
        opt = empty_options();
        opt.ctx = 4096;
        opt.dump_fd = -1;
        opt.routes_fd = -1;
        cand_words = 17;
        ngram = Engram::zeroed();
        ngram.map = map_buf.as_mut_ptr();
        ngram.multipliers = [1; 8];
        ngram.primes = [1; 48];
        DEC.dummy_buf = dec_alloc(64);
        DEC.bias_buf = dec_alloc((EXPERTS as usize) * size_of::<f32>());
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            (*y).gate_bias = DEC.bias_buf;
            (*y).gate_bias_vl = DEC.bias_buf;
            (*y).gate.n = EXPERTS;
            (*y).gate.k = DIM;
            (*y).wq_a.n = QRANK;
            (*y).wq_a.k = DIM;
            (*y).wkv.n = HEAD_DIM;
            (*y).wkv.k = DIM;
            (*y).wq_b.n = HEADS * HEAD_DIM;
            (*y).wq_b.k = QRANK;
            (*y).wo_a.n = OGROUPS * ORANK;
            (*y).wo_a.k = HEADS * HEAD_DIM;
            (*y).wo_b.n = DIM;
            (*y).wo_b.k = OGROUPS * ORANK;
            (*y).sh1.n = INTER;
            (*y).sh1.k = DIM;
            (*y).sh3.n = INTER;
            (*y).sh3.k = DIM;
            (*y).sh2.n = DIM;
            (*y).sh2.k = INTER;
        }
        head.n = VOCAB;
        head.k = DIM;
        active = &raw mut st;
        bound = &raw const st;
        history = st.history.as_mut_ptr();
        ETAB = dec_alloc(((2 * LAYERS + DRAFTS) as usize) * ETAB_STRIDE);
        FAST_RT = dec_alloc((LAYERS as usize) * (FEW as usize) * 16 * size_of::<c_int>());
        LAYER_ADDRS =
            dec_alloc((CACHE_LAYERS as usize) * (EXPERTS as usize) * size_of::<LayerExpertAddr>());
        INDIRECT = dec_alloc(((LAYERS + DRAFTS) as usize) * 6 * size_of::<u32>());
        ATGT = dec_alloc(((LAYERS + DRAFTS) as usize) * (FEW as usize) * size_of::<AttTarget>());
        KWTGT = dec_alloc((LAYERS as usize) * (FEW as usize) * size_of::<KvWinTarget>());
        PC = dec_alloc((FEW as usize) * (PREDICT as usize) * size_of::<c_int>());
        PT = dec_alloc((PREDICT as usize) * size_of::<c_int>());
        GPR = dec_alloc((FEW as usize) * (EXPERTS as usize) * size_of::<f32>());
        logits = dec_alloc((FEW as usize) * (VOCAB as usize) * size_of::<f32>());
        PARTS = dec_alloc((FEW as usize) * (DIM as usize) * 8 * size_of::<f32>());
        work_capacity(1);
        request_capacity(1);

        let mut cmd = empty_cmd();
        let tok: c_int = 1;

        // Streaming below EXPERTS mapped slots: commit layer 0 before aging, skip scan.
        DEC.commits = 0;
        DEC.age_calls = 0;
        DEC.commits_at_age = -1;
        DEC.reachable_calls = 0;
        DEC.slot_count = 1000;
        DEC.mapped_count = EXPERTS - 1;
        DEC.layers_reachable = 0;
        {
            let mut store_cell = crate::traits::ExpertStoreCell::new_running_for_test(
                super::traits_impl::DeepSeekStore::from_raw_for_test(core::ptr::NonNull::dangling()),
            );
            let mut guard = crate::traits::MoePassGuard::for_test(
                crate::traits::AdmittedPass::new(
                    crate::bytes::PassRows::ONE,
                    false,
                    crate::bytes::ModelBytes::ZERO,
                ),
                &mut store_cell,
            );
            step_rows(&raw mut cmd, &raw const tok, 1, 0, Some(&mut guard));
            check_eq(DEC.age_calls, 1);
            check_eq(DEC.commits_at_age, 1);
            check_eq(DEC.reachable_calls, 0);
        }
        // Dropping `guard` after mid-pass overlapped aging must not age a second time.
        check_eq(DEC.age_calls, 1);

        // Partial cache: layer 0 commits before aging, then layers 1..LAYERS-1 are scanned.
        DEC.commits = 0;
        DEC.age_calls = 0;
        DEC.commits_at_age = -1;
        DEC.reachable_calls = 0;
        DEC.slot_count = LAYERS * EXPERTS - 1;
        DEC.mapped_count = EXPERTS;
        DEC.layers_reachable = 0;
        step_rows(&raw mut cmd, &raw const tok, 1, 1, None);
        check_eq(DEC.commits_at_age, 1);
        check_eq(DEC.reachable_calls, LAYERS - 1);

        // Full residency: cache ages before check and runs the 3-commit zero-sync fast path.
        DEC.commits = 0;
        DEC.age_calls = 0;
        DEC.commits_at_age = -1;
        DEC.reachable_calls = 0;
        DEC.slot_count = LAYERS * EXPERTS;
        DEC.mapped_count = LAYERS * EXPERTS;
        DEC.layers_reachable = 1;
        {
            let mut store_cell = crate::traits::ExpertStoreCell::new_running_for_test(
                super::traits_impl::DeepSeekStore::from_raw_for_test(core::ptr::NonNull::dangling()),
            );
            let mut guard = crate::traits::MoePassGuard::for_test(
                crate::traits::AdmittedPass::new(
                    crate::bytes::PassRows::ONE,
                    false,
                    crate::bytes::ModelBytes::ZERO,
                ),
                &mut store_cell,
            );
            step_rows(&raw mut cmd, &raw const tok, 1, 2, Some(&mut guard));
            check_eq(DEC.age_calls, 1);
            check_eq(DEC.commits_at_age, 0);
            check_eq(DEC.commits, 3);
        }
        check_eq(DEC.age_calls, 1);

        // Single-row server decoding uses direct kernels; nrows == 2 uses batched kernels.
        K_kv_window = 1;
        K_kv_window_batch = 2;
        K_attend_scores = 3;
        K_attend_scores_batch = 4;
        K_attn_out = 5;
        K_attn_out_batch = 6;
        let mut s0 = State::zeroed();
        let mut s1 = State::zeroed();
        let rs = (&raw mut row_state).cast::<*mut State>();
        let rp = (&raw mut row_pos).cast::<c_int>();
        *rs = &raw mut s0;
        *rs.add(1) = &raw mut s1;
        *rp = 4;
        *rp.add(1) = 7;

        DEC.kernel_hits = [0; 16];
        nrows = 1;
        attention(
            &raw mut cmd,
            &super::types::Batch {
                m: 1,
                pos: 4,
                row: 0,
            },
            0,
        );
        nrows = 0;
        check_eq(DEC.kernel_hits[K_kv_window as usize], 1);
        check_eq(DEC.kernel_hits[K_kv_window_batch as usize], 0);
        check_eq(DEC.kernel_hits[K_attend_scores as usize], 1);
        check_eq(DEC.kernel_hits[K_attend_scores_batch as usize], 0);
        check_eq(DEC.kernel_hits[K_attn_out as usize], 1);
        check_eq(DEC.kernel_hits[K_attn_out_batch as usize], 0);
        check_eq(bound, active.cast_const());

        DEC.kernel_hits = [0; 16];
        nrows = 2;
        attention(
            &raw mut cmd,
            &super::types::Batch {
                m: 2,
                pos: 4,
                row: 0,
            },
            0,
        );
        nrows = 0;
        check_eq(DEC.kernel_hits[K_kv_window_batch as usize], 1);
        check_eq(DEC.kernel_hits[K_kv_window as usize], 0);
        check_eq(DEC.kernel_hits[K_attend_scores_batch as usize], 1);
        check_eq(DEC.kernel_hits[K_attend_scores as usize], 0);
        check_eq(DEC.kernel_hits[K_attn_out_batch as usize], 1);
        check_eq(DEC.kernel_hits[K_attn_out as usize], 0);

        // Engram read QoS priority and stack vs heap row index buffer.
        let erows = [[[0i64; ENGRAM_ROWS as usize]; 2]; (FEW + 1) as usize];
        let mut ecodes = [0u8; 8];
        let mut escales = [0u8; 8];
        DEC.xmalloc_calls = 0;
        DEC.last_async_priority = ThreadsPriority::Initiated;
        engram_read(
            0,
            erows.as_ptr(),
            1,
            ecodes.as_mut_ptr(),
            escales.as_mut_ptr(),
        );
        check_eq(DEC.last_async_priority, ThreadsPriority::Interactive);
        check_eq(DEC.xmalloc_calls, 0);

        DEC.xmalloc_calls = 0;
        DEC.last_async_priority = ThreadsPriority::Initiated;
        engram_read(
            1,
            erows.as_ptr(),
            FEW,
            ecodes.as_mut_ptr(),
            escales.as_mut_ptr(),
        );
        check_eq(DEC.last_async_priority, ThreadsPriority::Interactive);
        check_eq(DEC.xmalloc_calls, 0);

        DEC.xmalloc_calls = 0;
        DEC.last_async_priority = ThreadsPriority::Interactive;
        engram_read(
            0,
            erows.as_ptr(),
            FEW + 1,
            ecodes.as_mut_ptr(),
            escales.as_mut_ptr(),
        );
        check_eq(DEC.last_async_priority, ThreadsPriority::Initiated);
        check_eq(DEC.xmalloc_calls, 1);

        // Ratio-2 KV compressor fusion and dead input-copy skip on even positions.
        K_mv_fp8 = 7;
        K_mv_fp8_3 = 8;
        K_copy_rows = 9;
        let l2 = layer_ptr(2);
        (*l2).kv_source = 1;
        (*l2).ratio = 2;
        (*l2).src = 2;
        (*l2).c_wkv.n = HEAD_DIM;
        (*l2).c_wkv.k = DIM;
        (*l2).c_wkv.s = DEC.dummy_buf;
        (*l2).c_wgate.n = HEAD_DIM;
        (*l2).c_wgate.k = DIM;
        (*l2).c_wgate.s = DEC.dummy_buf;
        (*l2).i_wk.n = IDX_DIM;
        (*l2).i_wk.k = HEAD_DIM;
        (*l2).i_wk.s = DEC.dummy_buf;

        DEC.kernel_hits = [0; 16];
        attend_rows(&raw mut cmd, 2, 1, 4, 0, 0);
        check_eq(DEC.kernel_hits[K_mv_fp8_3 as usize], 1);
        check_eq(DEC.kernel_hits[K_mv_fp8 as usize], 0);
        check_eq(DEC.kernel_hits[K_copy_rows as usize], 2);

        DEC.kernel_hits = [0; 16];
        attend_rows(&raw mut cmd, 2, 1, 5, 0, 0);
        check_eq(DEC.kernel_hits[K_mv_fp8_3 as usize], 1);
        check_eq(DEC.kernel_hits[K_copy_rows as usize], 4);

        // Small-batch FP8 wo_b fuses hc_post up to MV_HC_POST_MAX_M = 2.
        K_hc_post = 10;
        K_mvm_fp8 = 11;
        K_mv_fp8_hc_post = 12;
        K_mvm_fp8_hc_post = 13;
        WIDE_FP8[0][0] = 14;
        WIDE_FP8[1][0] = 15;
        let l0 = layer_ptr(0);
        (*l0).wo_b.s = DEC.dummy_buf;

        let hc_args = |m: c_int| LinearHcPostArgs {
            w: &raw const (*l0).wo_b,
            m,
            input: &raw const OA,
            in_off: 0,
            lda: (OGROUPS * ORANK) as u32,
            mix: &raw const MA,
            res: &raw const HS,
            res_off: 0,
            out: &raw const H1,
        };
        for (m, expected) in [
            (1, K_mv_fp8_hc_post),
            (2, K_mvm_fp8_hc_post),
            (3, WIDE_FP8[0][0]),
            (4, WIDE_FP8[1][0]),
        ] {
            DEC.kernel_hits = [0; 16];
            linear_hc_post(&raw mut cmd, hc_args(m));
            check_eq(DEC.kernel_hits[expected as usize], 1);
            check_eq(DEC.kernel_hits[K_mvm_fp8 as usize], 0);
            check_eq(DEC.kernel_hits[K_hc_post as usize], c_int::from(m > 2));
        }

        // Ready-expert early commit order in routed_rows.
        let mut rt_buf = ptr::read(&raw const RT);
        assert!(rt_buf.size >= super::types::RT_ROW_INTS * size_of::<c_int>());
        rt_buf.zero_fill();
        for (k, slot) in rt_buf
            .as_slice_mut::<c_int>()
            .iter_mut()
            .take(TOPK as usize)
            .enumerate()
        {
            *slot = k as c_int;
        }
        let r_args = RoutedRowsArgs {
            ahead: AHEAD,
            inflight: INFLIGHT,
            approx: false,
            may_split: true,
        };
        let b1 = super::types::Batch {
            m: 1,
            pos: 0,
            row: 0,
        };
        DEC.commits = 0;
        DEC.commits_at_cancel = -1;
        DEC.is_ready_val = 1;
        cmd = empty_cmd();
        routed_rows(&raw mut cmd, &b1, 0, r_args, None);
        check_eq(DEC.commits, 1);
        check_eq(DEC.commits_at_cancel, 1);
        assert!(cmd.buffer.is_null());
        held_release();

        DEC.commits = 0;
        DEC.commits_at_cancel = -1;
        DEC.is_ready_val = 1;
        cmd = empty_cmd();
        routed_rows(&raw mut cmd, &b1, LAYERS - 1, r_args, None);
        check_eq(DEC.commits, 0);
        check_eq(DEC.commits_at_cancel, 0);
        assert!(!cmd.buffer.is_null());
        model_commit(&raw mut cmd);
        held_release();

        DEC.commits = 0;
        DEC.commits_at_cancel = -1;
        DEC.is_ready_val = 0;
        cmd = empty_cmd();
        routed_rows(&raw mut cmd, &b1, 0, r_args, None);
        check_eq(DEC.commits, 0);
        check_eq(DEC.commits_at_cancel, 0);
        assert!(!cmd.buffer.is_null());
        model_commit(&raw mut cmd);
        held_release();
        DEC.is_ready_val = 1;

        // Serial vs concurrent encoder selection and balanced parallel group on shared FP8.
        DEC.concurrent_begins = 0;
        prompt_pass = 0;
        verifying = 0;
        cmd = begin_ds_cmd(1);
        check_eq(cmd.concurrent, 0);
        check_eq(DEC.concurrent_begins, 0);
        cmd = begin_ds_cmd(KERNEL_ROWS);
        check_eq(cmd.concurrent, 0);
        check_eq(DEC.concurrent_begins, 0);
        verifying = 1;
        cmd = begin_ds_cmd(KERNEL_ROWS + 1);
        check_eq(cmd.concurrent, 1);
        check_eq(DEC.concurrent_begins, 1);
        verifying = 0;
        prompt_pass = 1;
        cmd = begin_ds_cmd(4);
        check_eq(cmd.concurrent, 1);
        check_eq(DEC.concurrent_begins, 2);
        DEC.parallel_begins = 0;
        (*l0).sh1.s = DEC.dummy_buf;
        (*l0).sh3.s = DEC.dummy_buf;
        work_capacity(4);
        let shared_prods = [
            Prod {
                w: &raw const (*l0).sh1,
                out: &raw const SHG,
                off: 0,
                ldy: INTER as u32,
            },
            Prod {
                w: &raw const (*l0).sh3,
                out: &raw const SHU,
                off: 0,
                ldy: INTER as u32,
            },
        ];
        products(
            &raw mut cmd,
            &shared_prods,
            4,
            &raw const XQ,
            0,
            DIM as u32,
            1,
        );
        check_eq(DEC.parallel_begins, 1);
        check_eq(cmd.parallel_depth, 0);
        prompt_pass = 0;

        // Release every host allocation and confirm zero leaks.
        let fixed = [
            &raw mut DEC.dummy_buf,
            &raw mut DEC.bias_buf,
            &raw mut ETAB,
            &raw mut FAST_RT,
            &raw mut LAYER_ADDRS,
            &raw mut INDIRECT,
            &raw mut ATGT,
            &raw mut KWTGT,
            &raw mut PC,
            &raw mut PT,
            &raw mut GPR,
            &raw mut logits,
            &raw mut PARTS,
        ];
        for b in fixed {
            dec_free(b);
        }
        for b in pass_request_buffer_ptrs() {
            dec_free(b);
        }
        for b in work_buffer_ptrs() {
            dec_free(b);
        }
        check_eq_msg(DEC.live_bytes, 0, "all decode host allocations released");
        reset_model_globals();
    }
}

// =========================================================================
// 2. Attention candidate offset tracking (`tests/unit/attention_candidate.c`)
// =========================================================================

/// Synthetic kernel ID for `index_score` spy tracking.
const SPY_SCORE: c_int = 102;
/// Synthetic kernel ID for `index_topk` spy tracking.
const SPY_SELECT: c_int = 101;

/// Captured candidate-mask buffer offsets for scoring and selection.
static mut CAND_KERNEL: c_int = 0;
/// Number of candidate-mask buffer bindings observed.
static mut CAND_OBSERVED: c_int = 0;
/// Non-zero once `IndexParams.cand` was observed as non-zero during scoring.
static mut CAND_MASKED: bool = false;
/// Bound byte offsets for `[score, select]`.
static mut CAND_OFFSETS: [usize; 2] = [0; 2];

/// Records active kernel ID for `attention_candidate`.
unsafe fn cand_spy_kernel(_c: *mut GpuCommandBuffer, k: c_int) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        CAND_KERNEL = k;
    }
}

/// Captures candidate-mask buffer offsets bound to score slot 6 and select slot 3.
unsafe fn cand_spy_buffer(_c: *mut GpuCommandBuffer, index: c_int, _b: *const Buf, offset: usize) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        if CAND_KERNEL == SPY_SCORE && index == 6 {
            CAND_OFFSETS[0] = offset;
            CAND_OBSERVED += 1;
        }
        if CAND_KERNEL == SPY_SELECT && index == 3 {
            CAND_OFFSETS[1] = offset;
            CAND_OBSERVED += 1;
        }
    }
}

/// Captures whether `IndexParams.cand` (word 3) is non-zero in score slot 5.
unsafe fn cand_spy_bytes(_c: *mut GpuCommandBuffer, index: c_int, data: *const c_void, _n: usize) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`; slot 5 receives `IndexParams`.
    unsafe {
        if CAND_KERNEL == SPY_SCORE && index == 5 {
            CAND_MASKED = *data.cast::<u32>().add(3) != 0;
        }
    }
}

/// Short attention preserves every position. Sparse layers reuse the first
/// layer's expansion only when all query rows fit the pass-local buffer.
#[test]
fn sparse_attention_workspace() {
    use super::state::{DLOG, K_gather_selected_kv};
    use super::types::IDX_TOPK;

    /// Nonzero address that distinguishes the workspace from the original page table.
    const DRAFT_ADDRESS: u64 = 0x1000;

    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hooks = TestHooks {
        gpu_parallel_begin: Some(noop_parallel),
        gpu_parallel_end: Some(noop_parallel),
        gpu_select_kernel: Some(dec_select_kernel),
        gpu_bind_buffer: Some(dec_bind_buffer),
        gpu_copy_bytes: Some(dec_copy_bytes),
        gpu_run_kernel: Some(noop_run_kernel),
        ..TestHooks::default()
    };
    let mut targets = vec![AttTarget::default(); (LAYERS * FEW) as usize];
    // SAFETY: The lock protects the model globals and the hooks leave all device
    // addresses opaque. Only the attention descriptors use actual host storage.
    unsafe {
        reset_model_globals();
        let _guard = HookGuard::install(&hooks);
        ATGT.ptr = targets.as_mut_ptr().cast();
        opt.ctx = 4096;
        verifying = 1;
        opt.family.deepseek.packed_state_rows = 1;
        sc_rows = FEW;
        let saved = DLOG;
        let saved_kernel = K_gather_selected_kv;
        let saved_hits = DEC.kernel_hits;
        DLOG = Buf {
            address: DRAFT_ADDRESS,
            size: (BLOCK * VOCAB) as usize * size_of::<f32>(),
            ..EMPTY_BUF
        };
        K_index_score = 1;
        K_index_topk = 2;
        K_gather_selected_kv = 3;
        let mut cmd = empty_cmd();
        // Layer 24 selects from layer 20. Layer 25 uses the same selection.
        for l in [24, 25] {
            let layer = layer_ptr(l);
            (*layer).ratio = 1;
            (*layer).index_source = c_int::from(l == 24);
            (*layer).src = 20;
        }
        for (rows, visible, draft, expand) in [
            (2, IDX_TOPK, BLOCK, false),
            (2, IDX_TOPK + 1, BLOCK, true),
            (4, IDX_TOPK + 4, BLOCK, true),
            (5, IDX_TOPK + 5, BLOCK, false),
            (FEW, IDX_TOPK + FEW, BLOCK, false),
            (2, IDX_TOPK + 2, 0, false),
        ] {
            opt.draft = draft;
            DEC.kernel_hits = [0; 16];
            for l in [24, 25] {
                attend_rows(&raw mut cmd, l, rows, visible - rows, 0, 0);
                for r in 0..rows {
                    let dst = targets[(l * FEW + r) as usize];
                    assert_eq!(dst.at.win.pos, (visible - rows + r) as u32);
                    assert_eq!(dst.at.packed, u32::from(!expand));
                    if expand {
                        let vectors = (rows * IDX_TOPK * HEAD_DIM) as usize * size_of::<u16>();
                        let offset = vectors + (r * (IDX_TOPK + 1)) as usize * size_of::<u32>();
                        assert_eq!(dst.comp, DRAFT_ADDRESS);
                        assert_eq!(dst.sel, DRAFT_ADDRESS + offset as u64);
                    } else {
                        assert_ne!(dst.comp, DRAFT_ADDRESS);
                    }
                }
            }
            let hits = DEC.kernel_hits;
            assert_eq!(
                hits[K_index_score as usize],
                c_int::from(visible > IDX_TOPK)
            );
            assert_eq!(hits[K_index_topk as usize], 1);
            assert_eq!(hits[K_gather_selected_kv as usize], c_int::from(expand));
        }
        DLOG = saved;
        K_gather_selected_kv = saved_kernel;
        DEC.kernel_hits = saved_hits;
        reset_model_globals();
    }
}

/// Verifies candidate bitmask offsets follow prompt row index across decoder compaction.
#[test]
fn attention_candidate() {
    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hooks = TestHooks {
        gpu_parallel_begin: Some(noop_parallel),
        gpu_parallel_end: Some(noop_parallel),
        gpu_select_kernel: Some(cand_spy_kernel),
        gpu_bind_buffer: Some(cand_spy_buffer),
        gpu_copy_bytes: Some(cand_spy_bytes),
        gpu_run_kernel: Some(noop_run_kernel),
        ..TestHooks::default()
    };
    // SAFETY: Serialized by `MODEL_TEST_LOCK`.
    unsafe {
        reset_model_globals();
        let _guard = HookGuard::install(&hooks);
        opt.ctx = 32_768;
        cand_words = 129;
        sc_rows = 256;
        let l24 = layer_ptr(24);
        (*l24).ratio = 1;
        (*l24).index_source = 1;
        (*l24).src = 20;
        K_index_score = SPY_SCORE;
        K_index_topk = SPY_SELECT;
        let mut c = empty_cmd();
        for row in [4, MB + 4] {
            CAND_OBSERVED = 0;
            CAND_MASKED = false;
            CAND_OFFSETS = [0; 2];
            attend_rows(&raw mut c, 24, 133, 16_384 + row, 0, row);
            let expected = (row as usize) * (cand_words as usize) * 4;
            check_eq(CAND_OBSERVED, 2);
            assert!(CAND_MASKED);
            check_eq(CAND_OFFSETS[0], expected);
            check_eq(CAND_OFFSETS[1], expected);
        }
        reset_model_globals();
    }
}

// =========================================================================
// 3. Reference activation codecs (`tests/unit/activation_format.c`)
// =========================================================================

/// Number of E4M3 activations packed per shared E8M0 scale block.
const REF_ACT_BLOCK: usize = 32;

/// Packed block of 32 E4M3 values plus one E8M0 exponent scale byte.
#[repr(C)]
#[derive(Clone, Copy, Eq, PartialEq)]
struct RefFp8Block {
    /// Quantized E4M3 codes.
    values: [u8; REF_ACT_BLOCK],
    /// Biased E8M0 power-of-two scale exponent.
    scale: u8,
}

/// Converts an FP32 value to BF16 using round-to-nearest-even and quiet-NaN preservation.
fn ref_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) as u16) | 0x40;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

/// Expands a BF16 bit pattern to FP32.
fn ref_from_bf16(u: u16) -> f32 {
    f32::from_bits(u32::from(u) << 16)
}

/// Multiplies `x` by `2^exp` for normal FP32 exponents (`-126 <= exp <= 127`).
fn pow2_scale(x: f32, exp: i32) -> f32 {
    x * f32::from_bits(((127 + exp) as u32) << 23)
}

/// Decodes one IEEE-like FP8 E4M3FN byte (`0x7f` / `0xff` are NaN) into FP32.
fn ref_from_e4m3(u: u8) -> f32 {
    let magnitude = u & 0x7f;
    let exponent = magnitude >> 3;
    let mantissa = magnitude & 7;
    let x = if magnitude == 127 {
        f32::NAN
    } else if exponent != 0 {
        pow2_scale(f32::from(mantissa + 8), i32::from(exponent) - 10)
    } else {
        pow2_scale(f32::from(mantissa), -9)
    };
    if (u & 0x80) != 0 { -x } else { x }
}

/// Encodes an FP32 scalar to the nearest finite E4M3FN code with ties-to-even rounding.
fn ref_e4m3(mut x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    if x.is_nan() {
        return sign | 0x7f;
    }
    x = x.abs();
    let mut lo = 0u8;
    let mut hi = 126u8;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if ref_from_e4m3(mid) <= x {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 126 {
        return sign | lo;
    }
    let below = f64::from(x) - f64::from(ref_from_e4m3(lo));
    let above = f64::from(ref_from_e4m3(lo + 1)) - f64::from(x);
    if above < below || (above == below && (lo & 1) != 0) {
        lo += 1;
    }
    sign | lo
}

/// Packs 32 finite FP32 values into a 33-byte E4M3+E8M0 block, returning `false` on non-finite input.
fn ref_fp8_pack(x: &[f32; REF_ACT_BLOCK], out: &mut RefFp8Block) -> bool {
    let mut amax = 1e-4f32;
    for &v in x {
        if !v.is_finite() {
            return false;
        }
        amax = amax.max(v.abs());
    }
    let bits = (amax * (1.0f32 / 448.0f32)).to_bits();
    let scale = (bits >> 23) + u32::from((bits & 0x007f_ffff) != 0);
    if scale == 0 || scale >= 255 {
        return false;
    }
    let s = f32::from_bits(scale << 23);
    let mut result = RefFp8Block {
        values: [0; REF_ACT_BLOCK],
        scale: scale as u8,
    };
    for (dst, &v) in result.values.iter_mut().zip(x.iter()) {
        *dst = ref_e4m3(v / s);
    }
    *out = result;
    true
}

/// Unpacks a 33-byte E4M3+E8M0 block back to 32 FP32 values.
fn ref_fp8_unpack(packed: &RefFp8Block, out: &mut [f32; REF_ACT_BLOCK]) {
    let scale = f32::from_bits(u32::from(packed.scale) << 23);
    for (dst, &code) in out.iter_mut().zip(packed.values.iter()) {
        *dst = ref_from_e4m3(code) * scale;
    }
}

/// Rounds an FP32 value to exact IEEE-754 binary16 bits (ties to even, full subnormal range).
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp == 128 {
        return if frac == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((frac >> 13) as u16)
        };
    }
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp >= -14 {
        let h_exp = ((exp + 15) as u32) << 10;
        let h_frac = frac >> 13;
        let rem = frac & 0x1fff;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0);
        return sign | ((h_exp | h_frac) + u32::from(round_up)) as u16;
    }
    if exp >= -25 {
        let mant = 0x0080_0000u32 | frac;
        let shift = (-1 - exp) as u32;
        let h_frac = mant >> shift;
        let half = 1u32 << (shift - 1);
        let rem = mant & ((1u32 << shift) - 1);
        let round_up = rem > half || (rem == half && (h_frac & 1) != 0);
        return sign | (h_frac + u32::from(round_up)) as u16;
    }
    sign
}

/// Converts IEEE-754 binary16 bits back to exact FP32.
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return if frac == 0 {
            f32::from_bits(sign | 0x7f80_0000)
        } else {
            f32::from_bits(sign | 0x7fc0_0000 | (frac << 13))
        };
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

/// Exhaustively verifies BF16, E4M3, 33-byte FP8 block packing, and scaled-FP16 exactness.
#[test]
fn activation_format() {
    for u in 0..=u16::MAX {
        let x = ref_from_bf16(u);
        if x.is_nan() {
            assert!(ref_from_bf16(ref_bf16(x)).is_nan());
        } else {
            assert_eq!(ref_bf16(x), u);
        }
    }
    for u in 0..0x7f7fu16 {
        let a = ref_from_bf16(u);
        let b = ref_from_bf16(u + 1);
        let m = ((f64::from(a) + f64::from(b)) / 2.0) as f32;
        let even = u + (u & 1);
        assert_eq!(ref_bf16(m), even);
        assert_eq!(ref_bf16(-m), even | 0x8000);
        let low = m.next_down();
        let high = m.next_up();
        assert_eq!(ref_bf16(low), u);
        assert_eq!(ref_bf16(high), u + 1);
        assert_eq!(ref_bf16(-low), u | 0x8000);
        assert_eq!(ref_bf16(-high), (u + 1) | 0x8000);
    }
    assert!(ref_from_bf16(ref_bf16(f32::from_bits(0x7f80_0001))).is_nan());

    for u in 0..=u8::MAX {
        let x = ref_from_e4m3(u);
        if !x.is_nan() {
            assert_eq!(ref_e4m3(x), u);
        }
    }
    for u in 0..126u8 {
        let a = ref_from_e4m3(u);
        let b = ref_from_e4m3(u + 1);
        let m = (a + b) / 2.0;
        let even = u + (u & 1);
        assert_eq!(ref_e4m3(m), even);
        assert_eq!(ref_e4m3(-m), even | 0x80);
        assert_eq!(ref_e4m3(m.next_down()), u);
        assert_eq!(ref_e4m3(m.next_up()), u + 1);
    }
    assert_eq!(ref_from_e4m3(0x01), pow2_scale(1.0, -9));
    assert_eq!(ref_from_e4m3(0x38), 1.0);
    assert_eq!(ref_from_e4m3(0x7e), 448.0);
    assert_eq!(ref_e4m3(500.0), 0x7e);
    assert_eq!(ref_e4m3(-500.0), 0xfe);

    assert_eq!(size_of::<RefFp8Block>(), 33);
    let mut x = [0.0f32; REF_ACT_BLOCK];
    let mut restored = [0.0f32; REF_ACT_BLOCK];
    let mut packed = RefFp8Block {
        values: [0; REF_ACT_BLOCK],
        scale: 0,
    };
    assert!(ref_fp8_pack(&x, &mut packed) && packed.scale == 105);
    x[0] = -0.0;
    assert!(ref_fp8_pack(&x, &mut packed) && packed.values[0] == 0x80);
    x[31] = 448.0;
    assert!(ref_fp8_pack(&x, &mut packed) && packed.scale == 127 && packed.values[31] == 126);
    x[31] = 448.0f32.next_up();
    assert!(ref_fp8_pack(&x, &mut packed) && packed.scale == 128);
    let before = packed;
    x[0] = f32::NAN;
    assert!(!ref_fp8_pack(&x, &mut packed) && packed == before);

    let inv_128 = pow2_scale(1.0, -7);
    for scale in 105u32..=247 {
        let s = f32::from_bits(scale << 23);
        for u in 0..127u8 {
            for sign in [0u8, 128u8] {
                let value = ref_from_e4m3(u | sign) * s;
                if !value.is_finite() {
                    continue;
                }
                assert_eq!(ref_from_bf16(ref_bf16(value)).to_bits(), value.to_bits());
                if value.abs() <= 511.75 {
                    let rt = f16_bits_to_f32(f32_to_f16_bits(value * 128.0)) * inv_128;
                    assert_eq!(rt.to_bits(), value.to_bits());
                }
            }
        }
    }
    for u in 0..127u8 {
        x = [0.0; REF_ACT_BLOCK];
        x[0] = ref_from_e4m3(u);
        x[1] = -x[0];
        x[31] = 448.0;
        assert!(ref_fp8_pack(&x, &mut packed));
        ref_fp8_unpack(&packed, &mut restored);
        for (a, b) in x.iter().zip(restored.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    let tiny = pow2_scale(1.0, -26);
    assert_eq!(
        ref_from_bf16(ref_bf16(tiny)),
        tiny,
        "BF16 preserves the small activation sample"
    );
    assert_ne!(
        f16_bits_to_f32(f32_to_f16_bits(tiny)),
        tiny,
        "FP16 loses the same small activation"
    );
}

// =========================================================================
// 4. Copy-on-write state fork (`tests/unit/state_fork.c`)
// =========================================================================

/// Host buffer accounting for the state-fork unit test.
static mut FORK_ALLOCATED: usize = 0;
/// Peak host buffer bytes allocated during `state_fork`.
static mut FORK_PEAK: usize = 0;
/// Non-zero while simulated GPU work is pending.
static mut FORK_PENDING: c_int = 0;
/// Count of frees attempted before pending GPU work synced.
static mut FORK_UNSAFE_FREES: c_int = 0;

/// Allocates a `0xd7`-filled host stand-in buffer capped at 64 MiB.
unsafe fn fork_alloc(n: usize) -> Buf {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        assert!(
            FORK_ALLOCATED + n <= (64usize << 20),
            "state test exceeded 64 MiB"
        );
        let p = ops::raw_xmalloc(n).cast::<u8>();
        ptr::write_bytes(p, 0xd7, n);
        FORK_ALLOCATED += n;
        FORK_PEAK = FORK_PEAK.max(FORK_ALLOCATED);
        Buf {
            gpu: ptr::null_mut(),
            obj: p.cast::<c_void>(),
            ptr: p,
            size: n,
            off: 0,
            address: p as usize as u64,
            memory: ptr::null_mut(),
            allocated: 0,
        }
    }
}

/// Frees a buffer allocated by [`fork_alloc`], checking `FORK_PENDING == 0`.
unsafe fn fork_free(b: *mut Buf) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        if (*b).obj.is_null() {
            return;
        }
        FORK_UNSAFE_FREES += FORK_PENDING;
        FORK_ALLOCATED -= (*b).size;
        libc::free((*b).obj);
        *b = EMPTY_BUF;
    }
}

/// Hook for `gpu_alloc` / `gpu_try_alloc_required` in `state_fork`.
unsafe fn fork_gpu_alloc(_g: *mut Gpu, _s: *mut MemorySlot, n: usize) -> Buf {
    // SAFETY: Delegates to `fork_alloc`.
    unsafe { fork_alloc(n) }
}

/// Clears `FORK_PENDING` on simulated GPU sync.
unsafe fn fork_sync(_g: *mut Gpu) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        FORK_PENDING = 0;
    }
}

/// Identity page rounding for exact proportional byte comparisons.
unsafe fn fork_round(bytes: usize) -> usize {
    bytes
}

/// Returns whether every byte of `b` from `first` onward equals `value`.
unsafe fn buf_filled(b: *const Buf, first: usize, value: u8) -> bool {
    // SAFETY: Caller supplies a valid allocated host `Buf`.
    unsafe {
        for i in first..(*b).size {
            if *(*b).ptr.add(i) != value {
                return false;
            }
        }
        true
    }
}

/// Creates a host-backed [`State`] sized for `positions` plus one guard token.
unsafe fn make_fork_state(positions: c_int) -> *mut State {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        let s = ops::raw_xmalloc(size_of::<State>()).cast::<State>();
        *s = State::zeroed();
        for l in 0..LAYERS as usize {
            (*s).ring[l] = fork_alloc(16);
            if (*layer_ptr(l as c_int)).kv_source != 0 {
                (*s).cstate[l] = fork_alloc(32);
            }
        }
        if opt.draft != 0 {
            for d in 0..DRAFTS as usize {
                (*s).dring[d] = fork_alloc(16);
            }
        }
        remember_state_layout();
        let layout = ds_kv_layout();
        kv_page_table_init(&raw mut (*s).kv, ds_kv_backend(), &raw const layout);
        assert_ne!(
            kv_page_table_prepare_write(&raw mut (*s).kv, 0, positions + 1),
            0,
            "KV page allocation failed"
        );
        s
    }
}

/// Computes the proportional bytes currently owned by `s`.
unsafe fn state_owned_bytes(s: *const State) -> usize {
    // SAFETY: Caller supplies a valid initialized `State`.
    unsafe {
        let mut n = if (*s).saved.is_null() {
            0
        } else {
            saved_bytes()
        };
        for l in 0..LAYERS as usize {
            n += (*s).ring[l].size + (*s).cstate[l].size;
        }
        if opt.draft != 0 {
            for d in 0..DRAFTS as usize {
                n += (*s).dring[d].size;
            }
        }
        n += (*s).kv.gpu_addrs.size;
        for p in 0..(*s).kv.npages as usize {
            let page = *(*s).kv.pages.add(p);
            n += (*page).buf.size / ((*page).refs as usize);
        }
        n
    }
}

/// Fills every rolling ring and compressor buffer of `src` with `value`.
unsafe fn fill_rolling(src: *mut State, value: u8) {
    // SAFETY: Caller supplies an initialized `State` with layer 2 as KV source.
    unsafe {
        for l in 0..LAYERS as usize {
            (*src).ring[l].fill_bytes(value);
        }
        (*src).cstate[2].fill_bytes(value);
        if opt.draft != 0 {
            for d in 0..DRAFTS as usize {
                (*src).dring[d].fill_bytes(value);
            }
        }
    }
}

/// Runs one snapshot-and-fork scenario for `(ratio, positions, large, draft)`.
unsafe fn run_fork_case(ratio: c_int, positions: c_int, large: bool, draft: c_int) {
    // SAFETY: Protected by `MODEL_TEST_LOCK` with active `state_slot`.
    unsafe {
        L = [Layer::zeroed(); LAYERS as usize];
        D = [Layer::zeroed(); DRAFTS as usize];
        opt.ctx = if large { 32_768 } else { 1024 };
        opt.draft = draft;
        let l2 = layer_ptr(2);
        (*l2).kv_source = 1;
        (*l2).ratio = ratio;
        let src_pos = if large { 2048 } else { positions + 32 };
        let src = make_fork_state(src_pos);
        let dst = make_fork_state(0);
        active = src;
        history = (*src).history.as_mut_ptr();
        bind(src);
        remember_state_layout();

        assert_eq!(deepseek_state_bytes(src, src_pos), state_owned_bytes(src));
        let fresh = make_fork_state(positions);
        assert_eq!(
            deepseek_state_bytes(ptr::null(), positions),
            state_owned_bytes(fresh)
        );
        deepseek_state_free(fresh);

        fill_rolling(src, 0x42);
        let fork_history = [11i32, 12, 13];
        ptr::copy_nonoverlapping(fork_history.as_ptr(), history, 3);
        let snap = deepseek_snapshot_take(src, positions, ptr::null());

        fill_rolling(src, 0x39);
        for i in 0..3 {
            *history.add(i) = 70 + i as i32;
            (*src).history[i] = 70 + i as i32;
        }
        for p in 0..(*src).kv.npages as usize {
            let base = (*(*src).kv.host_ptrs.add(p)).cast::<u8>();
            ptr::write_bytes(
                base.add((*l2).comp_off),
                (0x31 + p) as u8,
                ((*l2).kv_page_rows as usize) * (comp_row_bytes() as usize),
            );
            ptr::write_bytes(
                base.add((*l2).key_off),
                (0x51 + p) as u8,
                ((*l2).kv_page_rows as usize) * (key_row_bytes() as usize),
            );
        }
        let saved = saved_bytes();
        (*dst).saved = ops::raw_xmalloc(saved).cast::<u8>();
        ptr::write_bytes((*dst).saved, 0x67, saved);
        assert_eq!(deepseek_state_bytes(dst, 0), state_owned_bytes(dst));

        FORK_PENDING = 1;
        deepseek_state_copy(dst, src, positions);
        deepseek_snapshot_restore(dst, snap);
        let full_pages = (positions + 1) / DS_KV_PAGE_TOKENS;
        let need_pages = ((positions + 1) as usize).div_ceil(DS_KV_PAGE_TOKENS as usize) as c_int;
        assert_eq!((*dst).kv.npages, need_pages);
        for p in 0..full_pages as usize {
            let dp = *(*dst).kv.pages.add(p);
            let sp = *(*src).kv.pages.add(p);
            assert_eq!(dp, sp);
            assert_eq!((*sp).refs, 2);
        }
        if full_pages < need_pages {
            let p = full_pages as usize;
            let dp = *(*dst).kv.pages.add(p);
            let sp = *(*src).kv.pages.add(p);
            assert_ne!(dp, sp);
            assert_eq!((*dp).refs, 1);
        }
        for p in 0..need_pages as usize {
            assert_eq!(
                libc::memcmp(
                    *(*src).kv.host_ptrs.add(p),
                    *(*dst).kv.host_ptrs.add(p),
                    kv_page_bytes,
                ),
                0
            );
        }
        if full_pages > 0 {
            if positions >= DS_KV_PAGE_TOKENS {
                assert!(
                    deepseek_state_copy_bytes(src, positions, positions)
                        < deepseek_state_bytes(ptr::null(), positions)
                );
            }
            assert_eq!(deepseek_state_bytes(dst, positions), state_owned_bytes(dst));
            state_prepare_write(dst, 0, 1);
            let dp0 = *(*dst).kv.pages;
            let sp0 = *(*src).kv.pages;
            assert_ne!(dp0, sp0);
            assert_eq!((*sp0).refs, 1);
            assert_eq!((*dp0).refs, 1);
            *(*(*dst).kv.host_ptrs).cast::<u8>() ^= 0xff;
            assert_eq!(*(*(*src).kv.host_ptrs).cast::<u8>(), 0x31);
        }
        for l in 0..LAYERS as usize {
            assert!(buf_filled(&raw const (*dst).ring[l], 0, 0x42));
        }
        assert!(buf_filled(&raw const (*dst).cstate[2], 0, 0x42));
        if opt.draft != 0 {
            for d in 0..DRAFTS as usize {
                assert!(buf_filled(&raw const (*dst).dring[d], 0, 0x42));
            }
        }
        assert_eq!((*dst).history, fork_history);
        assert!((*dst).saved.is_null());
        check_eq(active, src);
        check_eq(*history, 70);
        assert!(buf_filled(&raw const (*src).ring[0], 0, 0x39));
        check_eq(FORK_PENDING, 0);
        check_eq(FORK_UNSAFE_FREES, 0);

        deepseek_snapshot_free(snap);
        active = ptr::null_mut();
        deepseek_state_free(dst);
        deepseek_state_free(src);
    }
}

/// Verifies new-state sizing and allocation survive eviction of the previously active state.
unsafe fn run_recreate_after_eviction() {
    // SAFETY: Protected by `MODEL_TEST_LOCK` with active `state_slot`.
    unsafe {
        L = [Layer::zeroed(); LAYERS as usize];
        D = [Layer::zeroed(); DRAFTS as usize];
        opt.ctx = 128;
        opt.draft = 0;
        let l2 = layer_ptr(2);
        (*l2).kv_source = 1;
        (*l2).ratio = 2;
        let seed = make_fork_state(0);
        bind(seed);
        base_state();
        kv_page_table_free(&raw mut (*seed).kv);
        libc::free(seed.cast::<c_void>());
        taken = 1;
        let first = active;
        let expected = state_owned_bytes(first);
        let ring = (*first).ring[0].size;
        let local = (*first).cstate[2].size;
        ds_state_free(first.cast::<ModelState>());
        check_eq(active, &raw mut parked);
        assert_eq!(deepseek_state_bytes(ptr::null(), 128), expected);
        let next = deepseek_state_new();
        assert!(!next.is_null());
        assert_eq!((*next).ring[0].size, ring);
        assert_ne!(ring, 0);
        assert_eq!((*next).cstate[2].size, local);
        assert_ne!(local, 0);
        assert_eq!(state_owned_bytes(next), expected);
        ds_state_free(next.cast::<ModelState>());
    }
}

/// Verifies copy-on-write prefix sharing, snapshot restore, split-on-write, and eviction recovery.
#[test]
fn state_fork() {
    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hooks = TestHooks {
        gpu_alloc: Some(fork_gpu_alloc),
        gpu_try_alloc_required: Some(fork_gpu_alloc),
        gpu_free: Some(fork_free),
        gpu_mark_to_free: Some(fork_free),
        gpu_set_resident: Some(noop_set_resident),
        gpu_commit_residency: Some(noop_commit_residency),
        gpu_round_up_to_pages: Some(fork_round),
        gpu_sync: Some(fork_sync),
        ..TestHooks::default()
    };
    // SAFETY: Serialized by `MODEL_TEST_LOCK`; all slots removed before freeing `memory`.
    unsafe {
        reset_model_globals();
        FORK_ALLOCATED = 0;
        FORK_PEAK = 0;
        FORK_PENDING = 0;
        FORK_UNSAFE_FREES = 0;
        let _guard = HookGuard::install(&hooks);

        let memory = memory_new();
        let mut account = MaybeUninit::<MemoryAccount>::zeroed();
        memory_account_init(
            memory,
            account.as_mut_ptr(),
            c"test model".as_ptr(),
            u64::MAX,
        );
        let mut work = empty_memory_slot();
        memory_slot_init(
            &raw mut work,
            account.as_mut_ptr(),
            MemoryKind::Model,
            ptr::null_mut(),
            c"workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        memory_slot_init(
            &raw mut state_slot,
            account.as_mut_ptr(),
            MemoryKind::State,
            ptr::null_mut(),
            c"state".as_ptr(),
            None,
            ptr::null_mut(),
        );
        work_slot = &raw mut work;

        run_fork_case(2, 545, true, 1);
        for ratio in 1..=2 {
            for positions in 255..=257 {
                run_fork_case(ratio, positions, false, positions & 1);
            }
        }
        run_recreate_after_eviction();
        check_eq_msg(FORK_ALLOCATED, 0, "all state fork host buffers released");
        assert!(FORK_PEAK > 0);

        memory_slot_remove(&raw mut state_slot);
        memory_slot_remove(&raw mut work);
        libc::free(memory.cast::<c_void>());
        reset_model_globals();
    }
}

// =========================================================================
// 5. Wide verification schedule (`tests/unit/verification_schedule.c`)
// =========================================================================

/// Current selected kernel ID in `verification_schedule`.
static mut VER_KERNEL: c_int = 0;
/// Total recorded kernel launches.
static mut VER_DISPATCHES: usize = 0;
/// Kernel ID per recorded launch.
static mut VER_KERNELS: [c_int; 12] = [0; 12];
/// `Mvm.m` row count per recorded vector-batch launch.
static mut VER_ROWS: [u32; 12] = [0; 12];
/// Input byte offset (slot 2) per recorded launch.
static mut VER_IN_OFF: [usize; 12] = [0; 12];
/// Output byte offset (slot 3) per recorded launch.
static mut VER_OUT_OFF: [usize; 12] = [0; 12];

/// Records kernel ID for `verification_schedule`.
unsafe fn ver_spy_kernel(_c: *mut GpuCommandBuffer, value: c_int) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        VER_KERNEL = value;
    }
}

/// Records input and output byte offsets for `verification_schedule`.
unsafe fn ver_spy_buffer(_c: *mut GpuCommandBuffer, index: c_int, _b: *const Buf, offset: usize) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        let i = VER_DISPATCHES;
        if index == 2 {
            VER_IN_OFF[i] = offset;
        }
        if index == 3 {
            VER_OUT_OFF[i] = offset;
        }
    }
}

/// Records `Mvm.m` (word 6 of inline parameter slot 4) for vector-batch kernels.
unsafe fn ver_spy_bytes(_c: *mut GpuCommandBuffer, index: c_int, bytes: *const c_void, _n: usize) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        if index == 4 && matches!(VER_KERNEL, 101 | 103..=105) {
            VER_ROWS[VER_DISPATCHES] = *bytes.cast::<u32>().add(6);
        }
    }
}

/// Commits one recorded dispatch entry for `verification_schedule`.
unsafe fn ver_spy_run(
    _c: *mut GpuCommandBuffer,
    _x: u32,
    _y: u32,
    _z: u32,
    _tx: u32,
    _ty: u32,
    _tz: u32,
) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        VER_KERNELS[VER_DISPATCHES] = VER_KERNEL;
        VER_DISPATCHES += 1;
    }
}

/// Verifies ring/pending margins and wide verification splitting into bounded vector kernels.
#[test]
fn verification_schedule() {
    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hooks = TestHooks {
        gpu_parallel_begin: Some(noop_parallel),
        gpu_parallel_end: Some(noop_parallel),
        gpu_select_kernel: Some(ver_spy_kernel),
        gpu_bind_buffer: Some(ver_spy_buffer),
        gpu_copy_bytes: Some(ver_spy_bytes),
        gpu_run_kernel: Some(ver_spy_run),
        ..TestHooks::default()
    };
    // SAFETY: Serialized by `MODEL_TEST_LOCK`.
    unsafe {
        reset_model_globals();
        VER_KERNEL = 0;
        VER_DISPATCHES = 0;
        VER_KERNELS = [0; 12];
        VER_ROWS = [0; 12];
        VER_IN_OFF = [0; 12];
        VER_OUT_OFF = [0; 12];
        let _guard = HookGuard::install(&hooks);

        opt.lookup = 0;
        assert_eq!(ring_rows(), WINDOW + REWIND);
        assert!(pending_rows() >= REWIND + 2);
        opt.draft = BLOCK;
        assert_eq!(ring_rows(), WINDOW + REWIND);
        opt.draft = 0;
        opt.lookup = 15;
        assert_eq!(ring_rows(), 143);
        assert!(pending_rows() >= 17);

        K_mvm_bf16 = 101;
        K_mm_bf16 = 102;
        K_mvm_fp8 = 103;
        WIDE_FP8[WIDE_COUNT - 1][0] = 104;
        WIDE_FP8[0][0] = 105;
        let mut weights = Lin {
            n: EXPERTS,
            k: DIM,
            ..Lin::zeroed()
        };
        let input = EMPTY_BUF;
        let output = EMPTY_BUF;
        let p = [Prod {
            w: &raw const weights,
            out: &raw const output,
            off: 128,
            ldy: EXPERTS as u32,
        }];
        let mut c = empty_cmd();

        verifying = 1;
        products(&raw mut c, &p, 16, &raw const input, 64, DIM as u32, 0);
        check_eq(VER_DISPATCHES, 2);
        check_eq(VER_ROWS[0], 8);
        check_eq(VER_ROWS[1], 8);
        check_eq(VER_KERNELS[0], 101);
        check_eq(VER_KERNELS[1], 101);
        check_eq(VER_IN_OFF[0], 64);
        check_eq(VER_IN_OFF[1], 64 + 8 * (DIM as usize) * 4);
        check_eq(VER_OUT_OFF[0], 128);
        check_eq(VER_OUT_OFF[1], 128 + 8 * (EXPERTS as usize) * 4);

        let w_ptr = &raw mut weights;
        VER_DISPATCHES = 0;
        (*w_ptr).s.obj = w_ptr.cast::<c_void>();
        products(&raw mut c, &p, 11, &raw const input, 64, DIM as u32, 1);
        check_eq(VER_DISPATCHES, 2);
        check_eq(VER_ROWS[0], 8);
        check_eq(VER_ROWS[1], 3);
        check_eq(VER_KERNELS[0], 104);
        check_eq(VER_KERNELS[1], 105);

        VER_DISPATCHES = 0;
        products(&raw mut c, &p, 10, &raw const input, 64, DIM as u32, 1);
        check_eq(VER_DISPATCHES, 2);
        check_eq(VER_ROWS[1], 2);
        check_eq(VER_KERNELS[1], 103);

        (*w_ptr).s.obj = ptr::null_mut();
        VER_DISPATCHES = 0;
        verifying = 0;
        products(&raw mut c, &p, 16, &raw const input, 64, DIM as u32, 0);
        check_eq(VER_DISPATCHES, 1);
        check_eq(VER_KERNELS[0], 102);

        reset_model_globals();
    }
}

// =========================================================================
// 6. Workspace resize & cooperative passes (`tests/unit/workspace.c`)
// =========================================================================

/// A single row still needs expert tile padding. Full batches fit both attention buffers.
#[test]
fn projection_storage_covers_padding_and_reuses_attention_memory() {
    use super::state::shared_projection_bytes;
    use super::types::{HEADS, MB};
    let attention = (HEADS * HEAD_DIM) as usize * size_of::<f32>();
    for rows in 1..=MB as usize {
        let (q, o, staging) = shared_projection_bytes(rows);
        assert_eq!((q, o), (rows * attention, rows * attention));
        // The wider GGUF kernel can fetch a full 64-pair tile past the live rows.
        let padded_pairs = rows * TOPK as usize + super::types::MOE_TILE_GGUF as usize;
        assert!(o.max(staging) >= padded_pairs * DIM as usize * size_of::<u16>());
    }
}

/// Maximum deferred buffers retained while simulated GPU work is pending.
const MAX_DEFERRED: usize = 512;
/// Guard byte sentinel surrounding every workspace test allocation.
const GUARD_BYTE: u8 = 0xa5;
/// Guard margin width on each side of a workspace test allocation.
const GUARD_LEN: usize = 16;

/// Live byte total tracked by the workspace test stand-in.
static mut WS_LIVE: usize = 0;
/// Peak live bytes observed during `workspace`.
static mut WS_PEAK: usize = 0;
/// Cumulative buffer allocation count.
static mut WS_ALLOCS: c_int = 0;
/// Non-zero while simulated GPU work is pending.
static mut WS_PENDING: c_int = 0;
/// Count of immediate frees attempted while `WS_PENDING != 0`.
static mut WS_UNSAFE_FREES: c_int = 0;
/// Set true if any guard byte was overwritten.
static mut WS_DAMAGED: bool = false;
/// Count of `expert_store_age_and_resize` calls (clock advances).
static mut WS_CLOCK_ADVANCES: c_int = 0;
/// Count of idle or aged cache maintenance invocations.
static mut WS_MAINTENANCE: c_int = 0;
/// Return flag for `gpu_has_finished` / `gpu_has_signaled`.
static mut WS_GPU_READY: c_int = 0;
/// Queue of buffers deferred until `ws_sync`.
static mut WS_LATER: [Buf; MAX_DEFERRED] = [EMPTY_BUF; MAX_DEFERRED];
/// Active entry count in `WS_LATER`.
static mut WS_NLATER: usize = 0;

/// Allocates a guarded host stand-in buffer for `workspace`.
unsafe fn ws_alloc(n: usize) -> Buf {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        assert!(
            n <= (32usize << 20) && WS_LIVE + n <= (256usize << 20),
            "workspace test exceeded its memory limit"
        );
        let p = ops::raw_xmalloc(n + 2 * GUARD_LEN).cast::<u8>();
        ptr::write_bytes(p, GUARD_BYTE, n + 2 * GUARD_LEN);
        WS_LIVE += n;
        WS_PEAK = WS_PEAK.max(WS_LIVE);
        WS_ALLOCS += 1;
        Buf {
            gpu: ptr::null_mut(),
            obj: p.cast::<c_void>(),
            ptr: p.add(GUARD_LEN),
            size: n,
            off: 0,
            address: 0,
            memory: ptr::null_mut(),
            allocated: 0,
        }
    }
}

/// Checks front/back guard bytes and frees a workspace stand-in buffer.
unsafe fn ws_free(b: *mut Buf) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        if (*b).obj.is_null() {
            return;
        }
        WS_UNSAFE_FREES += WS_PENDING;
        let p = (*b).obj.cast::<u8>();
        let sz = (*b).size;
        for i in 0..GUARD_LEN {
            if *p.add(i) != GUARD_BYTE || *p.add(GUARD_LEN + sz + i) != GUARD_BYTE {
                WS_DAMAGED = true;
            }
        }
        WS_LIVE -= sz;
        libc::free((*b).obj);
        *b = EMPTY_BUF;
    }
}

/// Defers buffer release while `WS_PENDING != 0`, matching `gpu_mark_to_free`.
unsafe fn ws_free_later(b: *mut Buf) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        if (*b).obj.is_null() {
            return;
        }
        if WS_PENDING == 0 {
            ws_free(b);
            return;
        }
        assert!(WS_NLATER < MAX_DEFERRED, "too many deferred frees");
        WS_LATER[WS_NLATER] = *b;
        WS_NLATER += 1;
        *b = EMPTY_BUF;
    }
}

/// Hook for `gpu_alloc` / `gpu_try_alloc_required` in `workspace`.
unsafe fn ws_gpu_alloc(_g: *mut Gpu, _s: *mut MemorySlot, n: usize) -> Buf {
    // SAFETY: Delegates to `ws_alloc`.
    unsafe { ws_alloc(n) }
}

/// Clears `WS_PENDING` and drains all deferred frees.
unsafe fn ws_sync(_g: *mut Gpu) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        WS_PENDING = 0;
        while WS_NLATER > 0 {
            WS_NLATER -= 1;
            let slot = (&raw mut WS_LATER).cast::<Buf>().add(WS_NLATER);
            ws_free(slot);
        }
    }
}

/// Returns simulated GPU completion readiness.
unsafe fn ws_has_finished(_g: *mut Gpu, _n: u64) -> c_int {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe { WS_GPU_READY }
}

/// Returns simulated GPU shared-event readiness.
unsafe fn ws_has_signaled(_ev: *mut GpuEvent, _v: u64) -> c_int {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe { WS_GPU_READY }
}

/// Records an `expert_store_age_and_resize` clock advance.
unsafe fn ws_adapt(_st: *mut ExpertStore) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        WS_CLOCK_ADVANCES += 1;
        WS_MAINTENANCE += 1;
    }
}

/// Records an `expert_store_resize_when_idle` maintenance pass without clock advance.
unsafe fn ws_idle(_st: *mut ExpertStore) {
    // SAFETY: Protected by `MODEL_TEST_LOCK`.
    unsafe {
        WS_MAINTENANCE += 1;
    }
}

/// Context shared across cooperative pass workspace-shrinking checks.
struct PassContext {
    /// Non-zero once the paused prefill pass is allowed to resume.
    allow_resume: c_int,
    /// Small decode workspace row target.
    small: c_int,
}

/// Readiness predicate for the paused cooperative prefill pass.
unsafe extern "C" fn pass_may_resume(context: *mut c_void) -> c_int {
    // SAFETY: `context` points to a live `PassContext` on the test stack.
    unsafe { (*context.cast::<PassContext>()).allow_resume }
}

/// Grows workspace to 64 rows and shrinks back to `small` inside one pass.
unsafe extern "C" fn pass_same_shrink_body(argument: *mut c_void) {
    // SAFETY: Runs on the test thread with `MODEL_TEST_LOCK` held.
    unsafe {
        let ctx = &*argument.cast::<PassContext>();
        deepseek_pass_begin();
        request_capacity(64);
        check_eq(work_rows, 64);
        request_capacity(1);
        check_eq(work_rows, ctx.small);
        check_eq(
            Q.size,
            (ctx.small as usize) * (HEADS as usize) * (HEAD_DIM as usize) * size_of::<f32>(),
        );
        deepseek_pass_end();
    }
}

/// Grows shared workspace in a prefill pass, yields during a concurrent decode pass, and releases.
unsafe extern "C" fn pass_prefill_yield_body(argument: *mut c_void) {
    // SAFETY: Runs on the test thread with `MODEL_TEST_LOCK` held.
    unsafe {
        let ctx = &*argument.cast::<PassContext>();
        deepseek_pass_begin();
        request_capacity(64);
        check_eq(work_rows, 64);
        let wait = PassWait {
            ready: Some(pass_may_resume),
            block: None,
            context: argument,
            kind: PASS_WAIT_OTHER,
            notify: None,
        };
        super::state::prepared_width = Some(3);
        pass_wait(&raw const wait);
        assert_eq!({ super::state::prepared_width }, Some(3));
        check_eq(work_rows, 64);
        deepseek_pass_release();
        check_eq(work_rows, ctx.small);
        check_eq(pass_work_rows, ctx.small);
        check_eq(request_rows, ctx.small);
        deepseek_pass_end();
    }
}

/// Decodes one row in a second pass while the prefill pass stays paused.
unsafe extern "C" fn pass_decode_during_prefill_body(_argument: *mut c_void) {
    // SAFETY: Runs on the test thread with `MODEL_TEST_LOCK` held.
    unsafe {
        deepseek_pass_begin();
        super::state::prepared_width = Some(4);
        request_capacity(1);
        check_eq(work_rows, 64);
        deepseek_pass_end();
    }
}

/// Grows shared workspace in a pass and exits without calling `deepseek_pass_release`.
unsafe extern "C" fn pass_end_shrink_body(_argument: *mut c_void) {
    // SAFETY: Runs on the test thread with `MODEL_TEST_LOCK` held.
    unsafe {
        deepseek_pass_begin();
        request_capacity(64);
        check_eq(work_rows, 64);
        deepseek_pass_end();
    }
}

/// Yields inside `model_sync` so the caller can inspect `PASS_WAIT_GPU` and `!pass_has_notify`.
unsafe extern "C" fn pass_sync_wait_body(_argument: *mut c_void) {
    // SAFETY: Runs on the test thread with `MODEL_TEST_LOCK` held.
    unsafe {
        last_committed = 1;
        model_sync();
        last_committed = 0;
    }
}

/// Yields inside `model_wait_signal` so the caller can inspect `PASS_WAIT_GPU`.
unsafe extern "C" fn pass_signal_wait_body(_argument: *mut c_void) {
    // SAFETY: Runs on the test thread with `MODEL_TEST_LOCK` held.
    unsafe {
        model_wait_signal(1);
    }
}

/// Allocates a cooperative [`Pass`] owning DeepSeek's `pass_own` variables.
unsafe fn make_test_pass(
    body: unsafe extern "C" fn(*mut c_void),
    argument: *mut c_void,
) -> *mut Pass {
    let vars = pass_own_vars();
    // SAFETY: Uses a 1 MiB stack matching `tests/unit/workspace.c`.
    unsafe {
        let p = pass_new(body, argument, 1usize << 20);
        pass_set_variables(p, vars.as_ptr(), vars.len() as c_int);
        p
    }
}

/// Verifies prompt growth/shrink, deferred frees, guard bytes, wide lookup capacity,
/// multi-pass peak workspace retention, and yield-poll GPU waits without notify callbacks.
#[test]
fn workspace() {
    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hooks = TestHooks {
        gpu_alloc: Some(ws_gpu_alloc),
        gpu_try_alloc_required: Some(ws_gpu_alloc),
        gpu_free: Some(ws_free),
        gpu_mark_to_free: Some(ws_free_later),
        gpu_set_resident: Some(noop_set_resident),
        gpu_commit_residency: Some(noop_commit_residency),
        gpu_sync: Some(ws_sync),
        gpu_check_finished: Some(dec_gpu_void),
        gpu_has_finished: Some(ws_has_finished),
        gpu_has_signaled: Some(ws_has_signaled),
        gpu_event_new: Some(dec_event_new),
        gpu_event_free: Some(dec_event_free),
        es_age_and_resize: Some(ws_adapt),
        es_resize_when_idle: Some(ws_idle),
        es_set_prompt_layer: Some(dec_es_layer),
        ..TestHooks::default()
    };
    // SAFETY: Serialized by `MODEL_TEST_LOCK`.
    unsafe {
        reset_model_globals();
        WS_LIVE = 0;
        WS_PEAK = 0;
        WS_ALLOCS = 0;
        WS_PENDING = 0;
        WS_UNSAFE_FREES = 0;
        WS_DAMAGED = false;
        WS_CLOCK_ADVANCES = 0;
        WS_MAINTENANCE = 0;
        WS_GPU_READY = 0;
        WS_NLATER = 0;
        let _guard = HookGuard::install(&hooks);

        opt.ctx = 4096;
        opt.draft = 1;
        cand_words = 17;
        Q = ws_alloc(128 * (HEADS as usize) * (HEAD_DIM as usize) * size_of::<f32>());
        O = ws_alloc(Q.size);
        request_capacity(64);
        let prompt_bytes = WS_LIVE;
        assert!(request_rows >= 64);
        assert!(HS.size >= 64 * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize));
        let mut hs_buf = ptr::read(&raw const HS);
        hs_buf.fill_bytes(0x19);

        WS_PENDING = 1;
        request_capacity(1);
        assert!(WS_NLATER > 0 && WS_UNSAFE_FREES == 0);
        ws_sync(ptr::null_mut());
        let decode_bytes = WS_LIVE;
        let small = (replay_margin() + 1).max(BATCH_ROWS) as usize;
        check_eq(request_rows, small as c_int);
        assert!(decode_bytes < prompt_bytes);
        check_eq(
            HS.size,
            small * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize),
        );
        check_eq(CAND.size, small * (cand_words as usize) * size_of::<u32>());
        check_eq(
            Q.size,
            small * (HEADS as usize) * (HEAD_DIM as usize) * size_of::<f32>(),
        );
        check_eq(O.size, Q.size);
        assert!(XB.size >= 128 * 3 * (DIM as usize) * 2);
        check_eq(*HS.ptr, 0);
        check_eq(*HS.ptr.add(HS.size - 1), 0);

        let before = WS_ALLOCS;
        for m in 1..=(small as c_int) {
            request_capacity(m);
        }
        check_eq(WS_ALLOCS, before);

        WS_PENDING = 1;
        request_capacity(32);
        assert!(request_rows >= 32);
        assert!(HS.size >= 32 * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize));
        assert!(WS_NLATER > 0 && WS_UNSAFE_FREES == 0);
        ws_sync(ptr::null_mut());
        request_capacity(1);
        check_eq(WS_LIVE, decode_bytes);

        opt.lookup = VERIFY_DRAFTS;
        request_capacity(1);
        check_eq(request_rows, VERIFY_DRAFTS + 1);
        let before_wide = WS_ALLOCS;
        for m in 1..=(VERIFY_DRAFTS + 1) {
            request_capacity(m);
        }
        check_eq(WS_ALLOCS, before_wide);
        assert!(WS_MAINTENANCE > 0);
        check_eq(WS_CLOCK_ADVANCES, 0);
        ws_sync(ptr::null_mut());

        // Cooperative pass-mode shrinking.
        let pass_small = (replay_margin() + 1).max(BATCH_ROWS);
        let mut ctx = PassContext {
            allow_resume: 0,
            small: pass_small,
        };
        let p_same = make_test_pass(pass_same_shrink_body, (&raw mut ctx).cast::<c_void>());
        assert_eq!(pass_resume(p_same), 1);
        pass_free(p_same);
        ws_sync(ptr::null_mut());

        let p_pre = make_test_pass(pass_prefill_yield_body, (&raw mut ctx).cast::<c_void>());
        assert_eq!(pass_resume(p_pre), 0);
        let p_dec = make_test_pass(
            pass_decode_during_prefill_body,
            (&raw mut ctx).cast::<c_void>(),
        );
        assert_eq!(pass_resume(p_dec), 1);
        pass_free(p_dec);
        ctx.allow_resume = 1;
        assert_eq!(pass_resume(p_pre), 1);
        pass_free(p_pre);
        ws_sync(ptr::null_mut());

        let p_end = make_test_pass(pass_end_shrink_body, (&raw mut ctx).cast::<c_void>());
        assert_eq!(pass_resume(p_end), 1);
        pass_free(p_end);
        check_eq(work_rows, pass_small);
        ws_sync(ptr::null_mut());

        // Multi-pass GPU waits yield-poll without notify callbacks.
        WS_GPU_READY = 0;
        let p_sync = make_test_pass(pass_sync_wait_body, ptr::null_mut());
        assert_eq!(pass_resume(p_sync), 0);
        assert_eq!(pass_waiting_for(p_sync), PASS_WAIT_GPU);
        assert_eq!(pass_has_notify(p_sync), 0);
        WS_GPU_READY = 1;
        assert_eq!(pass_resume(p_sync), 1);
        pass_free(p_sync);

        WS_GPU_READY = 0;
        let p_sig = make_test_pass(pass_signal_wait_body, ptr::null_mut());
        assert_eq!(pass_resume(p_sig), 0);
        assert_eq!(pass_waiting_for(p_sig), PASS_WAIT_GPU);
        assert_eq!(pass_has_notify(p_sig), 0);
        WS_GPU_READY = 1;
        assert_eq!(pass_resume(p_sig), 1);
        pass_free(p_sig);

        for b in pass_request_buffer_ptrs() {
            ws_free(b);
        }
        for b in work_buffer_ptrs() {
            ws_free(b);
        }
        check_eq_msg(WS_LIVE, 0, "all workspace allocations released");
        assert!(!WS_DAMAGED, "workspace buffer guards intact");
        assert!(WS_PEAK >= prompt_bytes);

        let _ = (&raw const EC, &raw const ES, &raw const MF);
        reset_model_globals();
    }
}

/// A smaller prompt must fit its existing workspace even when no extra RAM is available.
#[test]
fn workspace_shrinks_without_new_memory() {
    use crate::memory::{
        MemoryAdmission, memory_claim, memory_free, memory_release, memory_set_reserve,
        memory_usage,
    };
    use crate::platform::system_memory::SystemMemoryCounters;

    /// Reports no spare pages after the large prompt.
    unsafe extern "C" fn no_free_pages() -> SystemMemoryCounters {
        SystemMemoryCounters::default()
    }

    /// Charges each buffer through the real workspace account and records any refusal.
    unsafe fn allocate(_: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf {
        // SAFETY: The serialized test owns the mock buffers and the slot throughout the call.
        unsafe {
            let mut b = ws_alloc(size);
            if memory_claim(slot, size as u64, MemoryAdmission::Required) != 0 {
                b.memory = slot;
                b.allocated = size;
            }
            b
        }
    }

    /// Releases the charge of a completed mock buffer.
    unsafe fn release(b: *mut Buf) {
        // SAFETY: All mock command buffers are complete and every claim has one owner.
        unsafe {
            if !(*b).memory.is_null() {
                memory_release((*b).memory, (*b).allocated as u64);
            }
            ws_free(b);
        }
    }

    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hooks = TestHooks {
        gpu_alloc: Some(allocate),
        gpu_mark_to_free: Some(release),
        gpu_set_resident: Some(noop_set_resident),
        gpu_commit_residency: Some(noop_commit_residency),
        es_resize_when_idle: Some(ws_idle),
        ..TestHooks::default()
    };
    // SAFETY: The model lock serializes all access. The controller outlives its registered slot.
    unsafe {
        reset_model_globals();
        let _guard = HookGuard::install(&hooks);
        WS_LIVE = 0;
        WS_PENDING = 0;
        let memory = memory_new();
        let mut account = MaybeUninit::<MemoryAccount>::zeroed();
        memory_account_init(memory, account.as_mut_ptr(), c"model".as_ptr(), 0);
        let mut work = empty_memory_slot();
        memory_slot_init(
            &raw mut work,
            account.as_mut_ptr(),
            MemoryKind::Model,
            ptr::null_mut(),
            c"workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        work.automatic = 1;
        work_slot = &raw mut work;
        opt.ctx = 4096;
        cand_words = 17;
        work_capacity(64);
        request_capacity(64);
        let full = memory_usage(memory);
        memory_set_reserve(memory, 2 << 30, Some(no_free_pages), None);
        request_capacity(4);
        let small = memory_usage(memory);
        let live_bytes = WS_LIVE;
        for b in pass_request_buffer_ptrs()
            .into_iter()
            .chain(work_buffer_ptrs())
        {
            release(b);
        }
        let end = memory_usage(memory);
        reset_model_globals();
        memory_free(memory);
        assert_eq!(full.refusals, 0);
        assert!(live_bytes > 0 && (live_bytes as u64) < full.allocated);
        assert_eq!(
            small.refusals, 0,
            "a smaller workspace must not ask for more RAM"
        );
        assert_eq!(small.committed, live_bytes as u64);
        assert_eq!(small.allocated, small.committed);
        assert_eq!((end.committed, end.allocated), (0, 0));
    }
}

// =========================================================================
// 7. ABI metadata, chat template bytes, and trait bounds
// =========================================================================

/// Compile-time check enforcing every required model capability trait on [`DeepSeekModel`].
fn assert_deepseek_traits<M: ModelFamily + MoeModel + CausalLmModel + SpeculativeModel>() {
    assert_eq!(M::FAMILY, "DeepSeek V4.1");
    assert_eq!(M::MODEL_TYPES, &["deepseek_v41"]);
    assert_eq!(M::MAX_DRAFTS.get(), 5);
}

/// Verifies `deepseek_ops` metadata, `ds_chat` raw `0xff` media markers, and trait bounds.
#[test]
fn ops_metadata_chat_and_traits() {
    assert_deepseek_traits::<DeepSeekModel>();
    assert_eq!(deepseek_ops.max_drafts, BLOCK);
    assert_eq!(deepseek_ops.state_version, 1);
    assert!(deepseek_ops.is_loaded.is_some());
    assert!(deepseek_ops.decide.is_none());
    assert!(deepseek_ops.generate_image.is_none());
    assert!(deepseek_ops.generate_video.is_none());
    assert!(deepseek_ops.can_align_audio.is_none());
    assert!(deepseek_ops.align_audio.is_none());
    assert!(deepseek_ops.set_turn_budget.is_none());

    // SAFETY: `deepseek_ops` stores static NUL-terminated UTF-8 strings.
    unsafe {
        assert_eq!(
            CStr::from_ptr(deepseek_ops.family).to_bytes(),
            b"DeepSeek V4.1"
        );
        assert_eq!(
            CStr::from_ptr(deepseek_ops.media_token).to_bytes(),
            "<\u{ff5c}deepseek_image\u{ff5c}>".as_bytes()
        );
        assert_eq!(
            CStr::from_ptr(*deepseek_ops.model_types).to_bytes(),
            b"deepseek_v41"
        );
        assert!((*deepseek_ops.model_types.add(1)).is_null());

        let mut buf = [0 as c_char; 512];
        ds_chat(buf.as_mut_ptr(), buf.len(), c"hi".as_ptr(), 2, 0);
        let got = CStr::from_ptr(buf.as_ptr()).to_bytes();
        let mut want = Vec::new();
        want.extend_from_slice(
            "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}>".as_bytes(),
        );
        want.extend_from_slice(&[MEDIA_MARK_BYTE, b'\n', b'\n', MEDIA_MARK_BYTE, b'\n', b'\n']);
        want.extend_from_slice(b"hi");
        want.extend_from_slice("<\u{ff5c}Assistant\u{ff5c}></think>".as_bytes());
        assert_eq!(got, want.as_slice());

        ds_chat(buf.as_mut_ptr(), buf.len(), c"why".as_ptr(), 0, 50);
        let got_think = CStr::from_ptr(buf.as_ptr()).to_bytes();
        let want_think = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}System\u{ff5c}>Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<\u{ff5c}User\u{ff5c}>why<\u{ff5c}Assistant\u{ff5c}><think>";
        assert_eq!(got_think, want_think.as_bytes());

        // Zero capacity is a safe no-op.
        ds_chat(ptr::null_mut(), 0, c"x".as_ptr(), 1, 0);
    }
}

#[test]
fn top_near_misses_ranks_ties_and_ignores_used_and_nan() {
    let mut gate_logits = [-100.0f32; EXPERTS as usize];
    let mut used = [0u8; EXPERTS as usize];
    used[5] = 1;
    gate_logits[5] = 999.0;
    gate_logits[10] = 7.0;
    gate_logits[20] = 7.0;
    gate_logits[30] = 9.0;
    gate_logits[40] = f32::NAN;
    let mut out = [0; super::types::NEAR_MISSES as usize];
    let nt =
        crate::engine::expert_store::top_unselected(&gate_logits, &used, &mut out, |a, b| a > b);
    assert_eq!(nt, super::types::NEAR_MISSES as usize);
    assert_eq!(out[0], 30);
    assert_eq!(out[1], 10);
    assert_eq!(out[2], 20);
    assert!(!out[..nt].contains(&5));
    assert!(!out[..nt].contains(&40));
}

#[test]
fn deepseek_sealed_engine_entries_and_idle_before_load() {
    assert_eq!(
        crate::model::engine_load_moe::<super::DeepSeekModel>().kind(),
        crate::model::EngineLoadKind::Moe
    );
    assert_eq!(
        crate::model::engine_idle_moe::<super::DeepSeekModel>().kind(),
        crate::model::EngineLoadKind::Moe
    );
    // SAFETY: Idle callback safely returns `0` before any live model is opened.
    assert_eq!(
        unsafe { crate::model::engine_idle_moe::<super::DeepSeekModel>().call() },
        0
    );
}

/// Captured per-pass state pointers observed upon entering a new pass body.
struct PassEntryState {
    /// Value of `active` on first entry to the pass body.
    active: *mut State,
    /// Value of `history` on first entry to the pass body.
    history: *mut i32,
    /// Value of `bound` on first entry to the pass body.
    bound: *const State,
}

/// Records `active`, `history`, and `bound` on first entry to a cooperative pass.
unsafe extern "C" fn observe_pass_entry_body(argument: *mut c_void) {
    // SAFETY: Caller passes a valid `PassEntryState` pointer while `MODEL_TEST_LOCK` is held.
    unsafe {
        let out = argument.cast::<PassEntryState>();
        (*out).active = active;
        (*out).history = history;
        (*out).bound = bound;
    }
}

/// Verifies freeing an inactive sequence state defers rolling buffers and clears `bound`.
#[test]
fn state_free_defers_rolling_buffers_via_mark_to_free() {
    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hooks = TestHooks {
        gpu_alloc: Some(ws_gpu_alloc),
        gpu_try_alloc_required: Some(ws_gpu_alloc),
        gpu_free: Some(ws_free),
        gpu_mark_to_free: Some(ws_free_later),
        gpu_set_resident: Some(noop_set_resident),
        gpu_commit_residency: Some(noop_commit_residency),
        gpu_round_up_to_pages: Some(fork_round),
        gpu_sync: Some(ws_sync),
        ..TestHooks::default()
    };
    // SAFETY: Serialized by `MODEL_TEST_LOCK`; all slots and allocations are cleaned up.
    unsafe {
        reset_model_globals();
        WS_LIVE = 0;
        WS_PEAK = 0;
        WS_ALLOCS = 0;
        WS_PENDING = 0;
        WS_UNSAFE_FREES = 0;
        WS_DAMAGED = false;
        WS_NLATER = 0;
        let _guard = HookGuard::install(&hooks);

        let memory = memory_new();
        let mut account = MaybeUninit::<MemoryAccount>::zeroed();
        memory_account_init(
            memory,
            account.as_mut_ptr(),
            c"test model".as_ptr(),
            u64::MAX,
        );
        memory_slot_init(
            &raw mut state_slot,
            account.as_mut_ptr(),
            MemoryKind::State,
            ptr::null_mut(),
            c"state".as_ptr(),
            None,
            ptr::null_mut(),
        );

        opt.ctx = 128;
        opt.draft = 1;
        let l2 = layer_ptr(2);
        (*l2).kv_source = 1;
        (*l2).ratio = 2;
        for l in 0..LAYERS {
            (*layer_ptr(l)).ring.size = 16;
        }
        (*l2).cstate.size = 32;
        for d in 0..DRAFTS {
            (*super::state::draft_ptr(d)).ring.size = 16;
        }
        remember_state_layout();
        taken = 1;

        let s = deepseek_state_new();
        assert!(!s.is_null(), "state allocation failed");
        bound = s.cast_const();
        active = &raw mut parked;
        history = (&raw mut parked.history).cast::<i32>();

        WS_PENDING = 1;
        ds_state_free(s.cast::<ModelState>());
        let unsafe_frees = WS_UNSAFE_FREES;
        let deferred_count = WS_NLATER;
        let bound_after_free = bound;

        ws_sync(ptr::null_mut());
        let live_after_sync = WS_LIVE;
        let damaged = WS_DAMAGED;
        memory_slot_remove(&raw mut state_slot);
        libc::free(memory.cast::<c_void>());
        reset_model_globals();

        assert_eq!(
            unsafe_frees, 0,
            "state free must not immediately release GPU buffers while work is pending"
        );
        let expected_rolling = (LAYERS as usize) + 1 + (DRAFTS as usize);
        assert!(
            deferred_count >= expected_rolling,
            "all rolling buffers must use deferred gpu_mark_to_free (got {deferred_count}, need >= {expected_rolling})"
        );
        assert_ne!(
            bound_after_free,
            s.cast_const(),
            "freeing a previously bound state must detach bound"
        );
        assert_eq!(live_after_sync, 0);
        assert!(!damaged);
    }
}

/// Verifies a new pass starts parked so freeing the outer active state before resume is safe.
#[test]
fn pass_new_parks_active_state_before_resume() {
    let _lock = MODEL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let hooks = TestHooks {
        gpu_alloc: Some(ws_gpu_alloc),
        gpu_try_alloc_required: Some(ws_gpu_alloc),
        gpu_free: Some(ws_free),
        gpu_mark_to_free: Some(ws_free_later),
        gpu_set_resident: Some(noop_set_resident),
        gpu_commit_residency: Some(noop_commit_residency),
        gpu_round_up_to_pages: Some(fork_round),
        gpu_sync: Some(ws_sync),
        ..TestHooks::default()
    };
    // SAFETY: Serialized by `MODEL_TEST_LOCK`; all passes, states, and slots are released.
    unsafe {
        reset_model_globals();
        WS_LIVE = 0;
        WS_PEAK = 0;
        WS_ALLOCS = 0;
        WS_PENDING = 0;
        WS_UNSAFE_FREES = 0;
        WS_DAMAGED = false;
        WS_NLATER = 0;
        let _guard = HookGuard::install(&hooks);

        let memory = memory_new();
        let mut account = MaybeUninit::<MemoryAccount>::zeroed();
        memory_account_init(
            memory,
            account.as_mut_ptr(),
            c"test model".as_ptr(),
            u64::MAX,
        );
        memory_slot_init(
            &raw mut state_slot,
            account.as_mut_ptr(),
            MemoryKind::State,
            ptr::null_mut(),
            c"state".as_ptr(),
            None,
            ptr::null_mut(),
        );

        let mut stub_store = MaybeUninit::<ExpertStore>::zeroed();
        experts_store = stub_store.as_mut_ptr();

        opt.ctx = 128;
        opt.draft = 0;
        let l2 = layer_ptr(2);
        (*l2).kv_source = 1;
        (*l2).ratio = 2;
        for l in 0..LAYERS {
            (*layer_ptr(l)).ring.size = 16;
        }
        (*l2).cstate.size = 32;
        remember_state_layout();
        taken = 1;

        let base = deepseek_state_new();
        assert!(!base.is_null(), "base state allocation failed");
        deepseek_set_state_in_use(base);

        let mut obs1 = PassEntryState {
            active: ptr::null_mut(),
            history: ptr::null_mut(),
            bound: ptr::null(),
        };
        let p1 = deepseek_pass_new(observe_pass_entry_body, (&raw mut obs1).cast::<c_void>());
        let outer_active_after_new = active;
        let outer_history_after_new = history;
        deepseek_set_state_in_use(&raw mut parked);
        let p1_done = pass_resume(p1);
        pass_free(p1);

        let parked_mut = &raw mut parked;
        let parked_const = &raw const parked;
        let parked_history = (&raw mut parked.history).cast::<i32>();
        let base_history = (&raw mut (*base).history).cast::<i32>();

        if obs1.active != parked_mut || obs1.history != parked_history || obs1.bound != parked_const
        {
            ds_state_free(base.cast::<ModelState>());
            ws_sync(ptr::null_mut());
            experts_store = ptr::null_mut();
            memory_slot_remove(&raw mut state_slot);
            libc::free(memory.cast::<c_void>());
            reset_model_globals();
            panic!(
                "new pass must start parked instead of capturing outer active state \
                 (active={:?}, history={:?}, bound={:?})",
                obs1.active, obs1.history, obs1.bound
            );
        }

        // End-to-end check: free the previously active base state before first resume.
        deepseek_set_state_in_use(base);
        let mut obs2 = PassEntryState {
            active: ptr::null_mut(),
            history: ptr::null_mut(),
            bound: ptr::null(),
        };
        let p2 = deepseek_pass_new(observe_pass_entry_body, (&raw mut obs2).cast::<c_void>());
        ds_state_free(base.cast::<ModelState>());
        ws_sync(ptr::null_mut());
        let p2_done = pass_resume(p2);
        pass_free(p2);
        let final_active = active;

        experts_store = ptr::null_mut();
        memory_slot_remove(&raw mut state_slot);
        libc::free(memory.cast::<c_void>());
        let live_after = WS_LIVE;
        let damaged = WS_DAMAGED;
        reset_model_globals();

        assert_eq!(outer_active_after_new, base);
        assert_eq!(outer_history_after_new, base_history);
        assert_eq!(p1_done, 1);
        assert_eq!(p2_done, 1);
        assert_eq!(obs2.active, parked_mut);
        assert_eq!(obs2.history, parked_history);
        assert_eq!(obs2.bound, parked_const);
        assert_eq!(final_active, parked_mut);
        assert_eq!(live_after, 0);
        assert!(!damaged);
    }
}

/// Selection may use one sampled candidate. Later rows assume the original greedy token.
#[test]
fn sampled_candidate_ends_the_prefix_and_does_not_consume_target_draws() {
    use super::prediction::select_preview;
    use crate::engine::sampling::{DraftPreview, Sampler, sample_from_logits};
    let mut sampler = Sampler {
        temperature: 1.0,
        top_p: 1.0,
        ..Sampler::default()
    };
    sampler.set_seed(42);
    let initial = sampler;
    let preview_rows = [0.0; 12];
    let mut plain = sampler;
    let correct: [i32; 3] =
        core::array::from_fn(|_| sample_from_logits(&preview_rows[..4], &mut plain));
    let scores = [10.0; 3];
    let mut proposed = correct;
    // A second disagreement must be left alone after replacing the first.
    proposed[1] = (correct[1] + 1) % 4;
    proposed[2] = (correct[2] + 1) % 4;
    let original = proposed;
    let check = |values: &mut [i32], wait| {
        select_preview(
            DraftPreview::new(&sampler).unwrap(),
            &preview_rows,
            values,
            &scores,
            wait,
        )
    };
    assert_eq!(check(&mut proposed, 0.01), 2);
    assert_eq!(proposed, [correct[0], correct[1], original[2]]);
    assert_eq!(sampler, initial);
    let mut limited = original;
    assert_eq!(check(&mut limited, 0.1), 1);
    assert_eq!(limited, original);
    assert_eq!(check(&mut limited, 0.5), 0);
    assert_eq!(limited, original);
    let mut weak = correct;
    assert_eq!(
        select_preview(
            DraftPreview::new(&sampler).unwrap(),
            &preview_rows,
            &mut weak,
            &[10.0, -10.0, 10.0],
            0.0
        ),
        1
    );
    assert_eq!(weak, correct);

    // A different target distribution rejects the last candidate. The
    // same two draws and only those two draws must be consumed.
    let mut target = preview_rows;
    let different = (correct[1] + 1) % 4;
    target[4 + different as usize] = 100.0;
    let mut serial = initial;
    assert_eq!(sample_from_logits(&target[..4], &mut serial), correct[0]);
    let next = sample_from_logits(&target[4..8], &mut serial);
    assert_eq!(next, different);
    let mut accepted = 0;
    // SAFETY: Two proposals and their bonus row cover four tokens each.
    let emitted = unsafe {
        crate::engine::sampling::sample_verify_drafts(
            target.as_ptr(),
            4,
            proposed.as_ptr(),
            2,
            None,
            &raw mut sampler,
            &raw mut accepted,
        )
    };
    assert_eq!((accepted, emitted), (1, next));
    assert_eq!(sampler, serial);
}

/// Ineligible alternatives and invalid auxiliary scores keep the original candidates.
#[test]
fn draft_screening_declines_low_mass_alternatives() {
    use super::prediction::select_preview;
    use crate::engine::sampling::{DraftPreview, Sampler, sample_from_logits};
    let mut sampler = Sampler {
        temperature: 1.0,
        top_p: 1.0,
        ..Sampler::default()
    };
    sampler.set_seed(42);
    let row = [0.0; 16];
    let mut plain = sampler;
    let chosen = sample_from_logits(&row, &mut plain);
    let different = (chosen + 1) % 16;
    let mut token = [different];
    let preview = || DraftPreview::new(&sampler).unwrap();
    assert_eq!(select_preview(preview(), &row, &mut token, &[10.0], 0.0), 0);
    assert_eq!(token, [different]);
    assert_eq!(
        select_preview(preview(), &row, &mut [chosen], &[f32::NAN], 0.0),
        1
    );
}
