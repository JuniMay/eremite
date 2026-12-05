#include "check.h"
#include "base/error.h"
#include "engine/expert_store.h"
#include "engine/io.h"
#include "engine/kv_pages.h"
#include "model/deepseek/model.h"
#include "platform/threads.h"
#include <stdlib.h>
#include <string.h>

// Tests DeepSeek's streaming decode control flow without a Metal device or
// checkpoint: layer 0 submission order relative to expert-cache aging, O(1)
// reachability skipping, and full-resident zero-sync activation.

// Simulated GPU and expert-cache instrumentation counters.
static size_t fixture_live_bytes;
static uint64_t fixture_cmd_seq, fixture_sig_seq;
static int fixture_commits, fixture_age_calls, fixture_commits_at_age;
static int fixture_commits_at_cancel, fixture_is_ready_val = 1;
static int fixture_concurrent_begins, fixture_parallel_begins;
static int fixture_slot_count, fixture_mapped_count, fixture_layers_reachable;
static int fixture_reachable_calls;
static int fixture_kernel_hits[16];
static int fixture_xmalloc_calls;
static ThreadsPriority fixture_last_async_priority;
static ExpertStoreCounts fixture_es_counts;
static Buf fixture_dummy_buf, fixture_bias_buf;

// Allocates a host-backed buffer standing in for a Metal buffer.
static Buf fixture_alloc(size_t n) {
  size_t bytes = n ? n : 1;
  void *p = xmalloc(bytes);
  memset(p, 0, bytes);
  fixture_live_bytes += bytes;
  return (Buf){.obj = p, .ptr = p, .size = bytes, .address = (uint64_t)p};
}

// Frees a host-backed fixture buffer.
static void fixture_free(Buf *b) {
  if (!b->obj) return;
  fixture_live_bytes -= b->size;
  free(b->obj);
  *b = (Buf){0};
}

// Stands in for gpu_alloc and gpu_try_alloc_required.
static Buf fixture_gpu_alloc(Gpu *gpu, MemorySlot *slot, size_t n) {
  (void)gpu, (void)slot;
  return fixture_alloc(n);
}

// Stands in for gpu_mark_to_free by freeing immediately on the host.
static void fixture_mark_to_free(Buf *b) { fixture_free(b); }

// Stands in for gpu_begin and gpu_begin_detached.
static GpuCommandBuffer fixture_begin(Gpu *gpu) {
  return (GpuCommandBuffer){
      .gpu = gpu, .buffer = (void *)1, .number = ++fixture_cmd_seq};
}

// Stands in for gpu_begin_concurrent and gpu_begin_detached_concurrent.
static GpuCommandBuffer fixture_begin_concurrent(Gpu *gpu) {
  fixture_concurrent_begins++;
  return (GpuCommandBuffer){.gpu = gpu,
                            .buffer = (void *)1,
                            .number = ++fixture_cmd_seq,
                            .concurrent = 1};
}

// Stands in for gpu_parallel_begin.
static void fixture_parallel_begin(GpuCommandBuffer *c) {
  c->parallel_depth++;
  fixture_parallel_begins++;
}

// Stands in for gpu_parallel_end.
static void fixture_parallel_end(GpuCommandBuffer *c) {
  check(c->parallel_depth > 0, "gpu_parallel_end matches an open group");
  c->parallel_depth--;
}

// Stands in for gpu_commit and counts submitted command buffers.
static void fixture_commit(GpuCommandBuffer *c) {
  fixture_commits++;
  c->buffer = NULL;
}

// Stands in for gpu_select_kernel and counts dispatches per tracked kernel ID.
static void fixture_select_kernel(GpuCommandBuffer *c, int k) {
  (void)c;
  if (k > 0 &&
      k < (int)(sizeof fixture_kernel_hits / sizeof *fixture_kernel_hits))
    fixture_kernel_hits[k]++;
}

// Stands in for gpu_bind_buffer.
static void fixture_bind_buffer(GpuCommandBuffer *c, int idx, const Buf *b,
                                size_t off) {
  (void)c, (void)idx, (void)b, (void)off;
}

// Stands in for gpu_copy_bytes.
static void fixture_copy_bytes(GpuCommandBuffer *c, int idx, const void *p,
                               size_t n) {
  (void)c, (void)idx, (void)p, (void)n;
}

// Stands in for gpu_run_kernel.
static void fixture_run_kernel(GpuCommandBuffer *c, uint32_t gx, uint32_t gy,
                               uint32_t gz, uint32_t tx, uint32_t ty,
                               uint32_t tz) {
  (void)c, (void)gx, (void)gy, (void)gz, (void)tx, (void)ty, (void)tz;
}

// Stands in for gpu_run_kernel_indirect.
static void fixture_run_kernel_indirect(GpuCommandBuffer *c,
                                        const Buf *indirect, size_t off,
                                        uint32_t tx, uint32_t ty, uint32_t tz) {
  (void)c, (void)indirect, (void)off, (void)tx, (void)ty, (void)tz;
}

// Stands in for gpu_declare_read.
static void fixture_declare_read(GpuCommandBuffer *c, const Buf *b) {
  (void)c, (void)b;
}

// Stands in for gpu_signal.
static uint64_t fixture_signal(GpuCommandBuffer *c, GpuEvent *ev) {
  (void)c, (void)ev;
  return ++fixture_sig_seq;
}

// Stands in for gpu_sync, gpu_check_finished, and gpu_wait_signal.
static void fixture_sync(Gpu *gpu) { (void)gpu; }

static void fixture_check_finished(Gpu *gpu) { (void)gpu; }

static void fixture_wait_signal(GpuEvent *ev, uint64_t value) {
  (void)ev, (void)value;
}

static void fixture_keep_clock_up(GpuClockKeeper *k, double seconds) {
  (void)k, (void)seconds;
}

// Stands in for gpu_has_finished and gpu_has_signaled.
static int fixture_has_finished(Gpu *gpu, uint64_t number) {
  (void)gpu, (void)number;
  return 1;
}

static int fixture_has_signaled(GpuEvent *ev, uint64_t value) {
  (void)ev, (void)value;
  return 1;
}

// Stands in for gpu_event_new and gpu_event_free.
static GpuEvent *fixture_event_new(Gpu *gpu) {
  (void)gpu;
  return NULL;
}

static void fixture_event_free(GpuEvent *ev) { (void)ev; }

// Stands in for kv_page_table_needs_sync so states need no KV pages.
static int fixture_kv_needs_sync(const KvPageTable *t, int pos, int count) {
  (void)t, (void)pos, (void)count;
  return 0;
}

// Stands in for io_read_rows without touching disk.
static void fixture_io_read_rows(int fd, uint64_t off, uint32_t row_bytes,
                                 const int64_t *rows, int count, void *dst) {
  (void)fd, (void)off, (void)row_bytes, (void)rows, (void)count, (void)dst;
}

// Runs async tasks synchronously on the test thread and records priority.
static void fixture_threads_async(ThreadsGroup *g, ThreadsPriority p, void *ctx,
                                  void (*fn)(void *)) {
  (void)g;
  fixture_last_async_priority = p;
  fn(ctx);
}

// Wraps xmalloc to count heap allocations made by model code.
static void *fixture_xmalloc(size_t n) {
  fixture_xmalloc_calls++;
  return xmalloc(n);
}

// Records commit count at the moment expert_store_age_and_resize runs.
static void fixture_age_and_resize(ExpertStore *st) {
  (void)st;
  fixture_commits_at_age = fixture_commits;
  fixture_age_calls++;
}

// Stands in for expert_store_slot_count and expert_store_mapped_count.
static int fixture_get_slot_count(ExpertStore *st) {
  (void)st;
  return fixture_slot_count;
}

static int fixture_get_mapped_count(ExpertStore *st) {
  (void)st;
  return fixture_mapped_count;
}

// Records reachability scans and returns the configured reachability flag.
static int fixture_layer_is_reachable(ExpertStore *st, int layer,
                                      uint64_t *generation) {
  (void)st, (void)layer;
  fixture_reachable_calls++;
  *generation = 1;
  return fixture_layers_reachable;
}

// Stands in for remaining expert_store calls touched during step_rows.
static ExpertStoreCounts *fixture_counts(ExpertStore *st) {
  (void)st;
  return &fixture_es_counts;
}

static ExpertPlace fixture_locate(ExpertStore *st, int layer, int e) {
  (void)st, (void)layer, (void)e;
  return EXPERT_IN_MEMORY;
}

static int fixture_hold(ExpertStore *st, int layer, const int *e, int n) {
  (void)st, (void)layer, (void)e, (void)n;
  return 0;
}

static void fixture_release(ExpertStore *st, int layer, const int *e, int n) {
  (void)st, (void)layer, (void)e, (void)n;
}

static void fixture_hold_layer(ExpertStore *st, int layer) {
  (void)st, (void)layer;
}

static void fixture_release_layer(ExpertStore *st, int layer) {
  (void)st, (void)layer;
}

static void fixture_cancel_read_aheads(ExpertStore *st, int layer,
                                       const int *keep, int n) {
  (void)st, (void)layer, (void)keep, (void)n;
  fixture_commits_at_cancel = fixture_commits;
}

static void fixture_unprotect_read_aheads(ExpertStore *st, int layer) {
  (void)st, (void)layer;
}

static void fixture_credit_near_misses(ExpertStore *st, int layer, const int *e,
                                       int n) {
  (void)st, (void)layer, (void)e, (void)n;
}

static void fixture_read_ahead(ExpertStore *st, int layer, const int *e, int n,
                               int inflight) {
  (void)st, (void)layer, (void)e, (void)n, (void)inflight;
}

static int fixture_is_ready(ExpertStore *st, int layer, int e) {
  (void)st, (void)layer, (void)e;
  return fixture_is_ready_val;
}

static void fixture_wait_for_reads(ExpertStore *st, int layer, const int *e,
                                   int n) {
  (void)st, (void)layer, (void)e, (void)n;
}

static const Buf *fixture_get_buffer(ExpertStore *st, int layer, int e,
                                     uint32_t at[EXPERT_STORE_PARTS],
                                     int *fresh) {
  (void)st, (void)layer, (void)e;
  memset(at, 0, sizeof(uint32_t) * EXPERT_STORE_PARTS);
  *fresh = 0;
  return &fixture_dummy_buf;
}

static void fixture_count_use(ExpertStore *st, int layer, const int *e, int n) {
  (void)st, (void)layer, (void)e, (void)n;
}

static void fixture_resize_when_idle(ExpertStore *st) { (void)st; }

static void fixture_set_prompt_layer(ExpertStore *st, int layer) {
  (void)st, (void)layer;
}

#include "residency_stand_ins.h"
#define gpu_alloc fixture_gpu_alloc
#define gpu_try_alloc_required fixture_gpu_alloc
#define gpu_free fixture_free
#define gpu_mark_to_free fixture_mark_to_free
#define gpu_begin fixture_begin
#define gpu_begin_detached fixture_begin
#define gpu_begin_concurrent fixture_begin_concurrent
#define gpu_begin_detached_concurrent fixture_begin_concurrent
#define gpu_parallel_begin fixture_parallel_begin
#define gpu_parallel_end fixture_parallel_end
#define gpu_commit fixture_commit
#define gpu_select_kernel fixture_select_kernel
#define gpu_bind_buffer fixture_bind_buffer
#define gpu_copy_bytes fixture_copy_bytes
#define gpu_run_kernel fixture_run_kernel
#define gpu_run_kernel_indirect fixture_run_kernel_indirect
#define gpu_declare_read fixture_declare_read
#define gpu_signal fixture_signal
#define gpu_sync fixture_sync
#define gpu_check_finished fixture_check_finished
#define gpu_wait_signal fixture_wait_signal
#define gpu_keep_clock_up fixture_keep_clock_up
#define gpu_has_finished fixture_has_finished
#define gpu_has_signaled fixture_has_signaled
#define gpu_event_new fixture_event_new
#define gpu_event_free fixture_event_free
#define kv_page_table_needs_sync fixture_kv_needs_sync
#define io_read_rows fixture_io_read_rows
#define threads_async fixture_threads_async
#define xmalloc fixture_xmalloc
#define expert_store_age_and_resize fixture_age_and_resize
#define expert_store_slot_count fixture_get_slot_count
#define expert_store_mapped_count fixture_get_mapped_count
#define expert_store_layer_is_reachable fixture_layer_is_reachable
#define expert_store_counts fixture_counts
#define expert_store_locate fixture_locate
#define expert_store_hold fixture_hold
#define expert_store_release fixture_release
#define expert_store_hold_layer fixture_hold_layer
#define expert_store_release_layer fixture_release_layer
#define expert_store_cancel_read_aheads fixture_cancel_read_aheads
#define expert_store_unprotect_read_aheads fixture_unprotect_read_aheads
#define expert_store_credit_near_misses fixture_credit_near_misses
#define expert_store_read_ahead fixture_read_ahead
#define expert_store_is_ready fixture_is_ready
#define expert_store_wait_for_reads fixture_wait_for_reads
#define expert_store_get_buffer fixture_get_buffer
#define expert_store_count_use fixture_count_use
#define expert_store_resize_when_idle fixture_resize_when_idle
#define expert_store_set_prompt_layer fixture_set_prompt_layer
#include "model/deepseek/model.c"
#undef gpu_alloc
#undef gpu_try_alloc_required
#undef gpu_free
#undef gpu_mark_to_free
#undef gpu_begin
#undef gpu_begin_detached
#undef gpu_begin_concurrent
#undef gpu_begin_detached_concurrent
#undef gpu_parallel_begin
#undef gpu_parallel_end
#undef gpu_commit
#undef gpu_select_kernel
#undef gpu_bind_buffer
#undef gpu_copy_bytes
#undef gpu_run_kernel
#undef gpu_run_kernel_indirect
#undef gpu_declare_read
#undef gpu_signal
#undef gpu_sync
#undef gpu_check_finished
#undef gpu_wait_signal
#undef gpu_keep_clock_up
#undef gpu_has_finished
#undef gpu_has_signaled
#undef gpu_event_new
#undef gpu_event_free
#undef kv_page_table_needs_sync
#undef io_read_rows
#undef threads_async
#undef xmalloc
#undef expert_store_age_and_resize
#undef expert_store_slot_count
#undef expert_store_mapped_count
#undef expert_store_layer_is_reachable
#undef expert_store_counts
#undef expert_store_locate
#undef expert_store_hold
#undef expert_store_release
#undef expert_store_hold_layer
#undef expert_store_release_layer
#undef expert_store_cancel_read_aheads
#undef expert_store_unprotect_read_aheads
#undef expert_store_credit_near_misses
#undef expert_store_read_ahead
#undef expert_store_is_ready
#undef expert_store_wait_for_reads
#undef expert_store_get_buffer
#undef expert_store_count_use
#undef expert_store_resize_when_idle
#undef expert_store_set_prompt_layer

// Initializes minimal host state and buffers so step_rows can run without GPU.
static void init_fixture(State *st, int32_t map_buf[4]) {
  opt = (Options){.ctx = 4096, .dump_fd = -1, .routes_fd = -1};
  cand_words = 17;
  memset(&ngram, 0, sizeof ngram);
  for (int i = 0; i < 4; i++) map_buf[i] = i;
  ngram.map = map_buf;
  for (int i = 0; i < 8; i++) ngram.multipliers[i] = 1;
  for (int i = 0; i < 48; i++) ngram.primes[i] = 1;
  fixture_dummy_buf = fixture_alloc(64);
  fixture_bias_buf = fixture_alloc(EXPERTS * sizeof(float));
  for (int l = 0; l < LAYERS; l++) {
    L[l].gate_bias = fixture_bias_buf;
    L[l].gate_bias_vl = fixture_bias_buf;
    L[l].gate.n = EXPERTS;
    L[l].gate.k = DIM;
    L[l].wq_a.n = QRANK;
    L[l].wq_a.k = DIM;
    L[l].wkv.n = HEAD_DIM;
    L[l].wkv.k = DIM;
    L[l].wq_b.n = HEADS * HEAD_DIM;
    L[l].wq_b.k = QRANK;
    L[l].wo_a.n = OGROUPS * ORANK;
    L[l].wo_a.k = HEADS * HEAD_DIM;
    L[l].wo_b.n = DIM;
    L[l].wo_b.k = OGROUPS * ORANK;
    L[l].sh1.n = INTER;
    L[l].sh1.k = DIM;
    L[l].sh3.n = INTER;
    L[l].sh3.k = DIM;
    L[l].sh2.n = DIM;
    L[l].sh2.k = INTER;
  }
  head.n = VOCAB;
  head.k = DIM;
  memset(st, 0, sizeof *st);
  active = st;
  bound = st;
  history = st->history;
  ETAB = fixture_alloc((size_t)(2 * LAYERS + DRAFTS) * ETAB_STRIDE);
  FAST_RT = fixture_alloc((size_t)LAYERS * FEW * 16 * sizeof(int));
  LAYER_ADDRS =
      fixture_alloc((size_t)CACHE_LAYERS * EXPERTS * sizeof(LayerExpertAddr));
  INDIRECT = fixture_alloc((size_t)(LAYERS + DRAFTS) * 6 * sizeof(uint32_t));
  ATGT = fixture_alloc((size_t)(LAYERS + DRAFTS) * FEW * sizeof(AttTarget));
  KWTGT = fixture_alloc((size_t)LAYERS * FEW * sizeof(KvWinTarget));
  PC = fixture_alloc((size_t)FEW * PREDICT * sizeof(int));
  PT = fixture_alloc((size_t)PREDICT * sizeof(int));
  GPR = fixture_alloc((size_t)FEW * EXPERTS * sizeof(float));
  logits = fixture_alloc((size_t)FEW * VOCAB * sizeof(float));
  PARTS = fixture_alloc((size_t)FEW * DIM * 8 * sizeof(float));
  work_capacity(1);
  request_capacity(1);
}

// Releases all buffers allocated by the host fixture.
static void cleanup_fixture(void) {
  Buf *all[] = {&fixture_dummy_buf,
                &fixture_bias_buf,
                &ETAB,
                &FAST_RT,
                &LAYER_ADDRS,
                &INDIRECT,
                &ATGT,
                &KWTGT,
                &PC,
                &PT,
                &GPR,
                &logits,
                &PARTS,
                &HS,
                &MF,
                &SEL,
                &CAND,
                &IMG,
                &EC[0],
                &ES[0],
                &EC[1],
                &ES[1],
                &H1,
                &MA,
                &PART,
                &X,
                &XQ,
                &QA,
                &QR,
                &QRQ,
                &Q,
                &O,
                &OA,
                &AO,
                &KV,
                &CK,
                &CS,
                &LAT,
                &IK,
                &QI,
                &IW,
                &SC,
                &GL,
                &GP,
                &RT,
                &PR,
                &SHG,
                &SHU,
                &SHH,
                &SHO,
                &EROW,
                &EX,
                &EKV,
                &MH,
                &YK,
                &TILES,
                &XH,
                &MHH,
                &XB,
                &PTOK,
                &PW,
                &TP,
                &WIN};
  for (size_t i = 0; i < sizeof all / sizeof *all; i++) fixture_free(all[i]);
}

int main(void) {
  State st;
  int32_t map_buf[4];
  init_fixture(&st, map_buf);
  GpuCommandBuffer cmd = {0};
  int tok = 1;

  // Streaming mode with fewer than EXPERTS mapped slots: layer 0 must be
  // committed before cache aging and no per-layer reachability scan runs.
  fixture_commits = 0;
  fixture_age_calls = 0;
  fixture_commits_at_age = -1;
  fixture_reachable_calls = 0;
  fixture_slot_count = 1000;
  fixture_mapped_count = EXPERTS - 1;
  fixture_layers_reachable = 0;
  step_rows(&cmd, &tok, 1, 0);
  check(fixture_age_calls == 1, "streaming step ages the expert cache once");
  check(fixture_commits_at_age == 1,
        "streaming step commits layer 0 front before aging the expert cache");
  check(fixture_reachable_calls == 0,
        "streaming step skips layer reachability scan below EXPERTS mapped");

  // Streaming mode with enough mapped slots for single layers, still below
  // full-model residency: layer 0 commits before cache aging and only layers
  // 1..LAYERS-1 are checked for reachability.
  fixture_commits = 0;
  fixture_age_calls = 0;
  fixture_commits_at_age = -1;
  fixture_reachable_calls = 0;
  fixture_slot_count = LAYERS * EXPERTS - 1;
  fixture_mapped_count = EXPERTS;
  fixture_layers_reachable = 0;
  step_rows(&cmd, &tok, 1, 1);
  check(fixture_commits_at_age == 1,
        "partial-cache step still commits layer 0 before cache aging");
  check(fixture_reachable_calls == LAYERS - 1,
        "partial-cache step scans layers 1..LAYERS-1 after layer 0 commit");

  // Full-model residency: cache aging precedes the all-resident check and
  // step_rows takes the 3-commit zero-sync fast path.
  fixture_commits = 0;
  fixture_age_calls = 0;
  fixture_commits_at_age = -1;
  fixture_reachable_calls = 0;
  fixture_slot_count = LAYERS * EXPERTS;
  fixture_mapped_count = LAYERS * EXPERTS;
  fixture_layers_reachable = 1;
  step_rows(&cmd, &tok, 1, 2);
  check(fixture_age_calls == 1, "all-resident step ages the expert cache once");
  check(fixture_commits_at_age == 0,
        "all-resident step ages the cache before the zero-sync fast check");
  check(fixture_commits == 3,
        "all-resident step uses the 3-commit zero-sync path");

  // Single-row server decoding (nrows == 1) must use direct single-row
  // attention kernels instead of batched descriptor-based kernels; nrows > 1
  // must keep using the batched kernels.
  K_kv_window = 1;
  K_kv_window_batch = 2;
  K_attend_scores = 3;
  K_attend_scores_batch = 4;
  K_attn_out = 5;
  K_attn_out_batch = 6;
  State s0 = {0}, s1 = {0};
  row_state[0] = &s0;
  row_state[1] = &s1;
  row_pos[0] = 4;
  row_pos[1] = 7;

  memset(fixture_kernel_hits, 0, sizeof fixture_kernel_hits);
  nrows = 1;
  attention(&cmd, &(Batch){1, 4, 0}, 0);
  nrows = 0;
  check(fixture_kernel_hits[K_kv_window] == 1 &&
            fixture_kernel_hits[K_kv_window_batch] == 0,
        "nrows == 1 uses direct kv_window instead of kv_window_batch");
  check(fixture_kernel_hits[K_attend_scores] == 1 &&
            fixture_kernel_hits[K_attend_scores_batch] == 0,
        "nrows == 1 uses direct attend_scores instead of attend_scores_batch");
  check(fixture_kernel_hits[K_attn_out] == 1 &&
            fixture_kernel_hits[K_attn_out_batch] == 0,
        "nrows == 1 uses direct attn_out instead of attn_out_batch");
  check(bound == active, "nrows == 1 restores active state binding");

  memset(fixture_kernel_hits, 0, sizeof fixture_kernel_hits);
  nrows = 2;
  attention(&cmd, &(Batch){2, 4, 0}, 0);
  nrows = 0;
  check(fixture_kernel_hits[K_kv_window_batch] == 1 &&
            fixture_kernel_hits[K_kv_window] == 0,
        "nrows == 2 uses kv_window_batch");
  check(fixture_kernel_hits[K_attend_scores_batch] == 1 &&
            fixture_kernel_hits[K_attend_scores] == 0,
        "nrows == 2 uses attend_scores_batch");
  check(fixture_kernel_hits[K_attn_out_batch] == 1 &&
            fixture_kernel_hits[K_attn_out] == 0,
        "nrows == 2 uses attn_out_batch");

  // Decode-sized Engram reads (m <= FEW) must dispatch scale reads at
  // THREADS_INTERACTIVE without heap allocation; larger prompt batches keep
  // THREADS_INITIATED.
  int64_t erows[FEW + 1][2][ENGRAM_ROWS] = {0};
  uint8_t ecodes[8] = {0}, escales[8] = {0};
  fixture_xmalloc_calls = 0;
  fixture_last_async_priority = THREADS_INITIATED;
  engram_read(0, erows, 1, ecodes, escales);
  check(fixture_last_async_priority == THREADS_INTERACTIVE,
        "engram_read (m=1) dispatches scale reads at THREADS_INTERACTIVE");
  check(fixture_xmalloc_calls == 0,
        "engram_read (m=1) avoids heap allocation for row indices");

  fixture_xmalloc_calls = 0;
  fixture_last_async_priority = THREADS_INITIATED;
  engram_read(1, erows, FEW, ecodes, escales);
  check(fixture_last_async_priority == THREADS_INTERACTIVE,
        "engram_read (m=FEW) dispatches scale reads at THREADS_INTERACTIVE");
  check(fixture_xmalloc_calls == 0,
        "engram_read (m=FEW) avoids heap allocation for row indices");

  fixture_xmalloc_calls = 0;
  fixture_last_async_priority = THREADS_INTERACTIVE;
  engram_read(0, erows, FEW + 1, ecodes, escales);
  check(fixture_last_async_priority == THREADS_INITIATED,
        "engram_read (m>FEW) keeps THREADS_INITIATED for prompt batches");
  check(fixture_xmalloc_calls == 1,
        "engram_read (m>FEW) heap-allocates index buffer");

  // Ratio-2 KV compressor in attend_rows must fuse c_wkv + c_wgate into one
  // multi-matrix dispatch and skip cstate->CK/CS staging copies when no
  // compression group completes (even single-token decode positions).
  K_mv_fp8 = 7;
  K_mv_fp8_3 = 8;
  K_copy_rows = 9;
  L[2].kv_source = 1;
  L[2].ratio = 2;
  L[2].src = 2;
  L[2].c_wkv.n = HEAD_DIM;
  L[2].c_wkv.k = DIM;
  L[2].c_wkv.s = fixture_dummy_buf;
  L[2].c_wgate.n = HEAD_DIM;
  L[2].c_wgate.k = DIM;
  L[2].c_wgate.s = fixture_dummy_buf;
  L[2].i_wk.n = IDX_DIM;
  L[2].i_wk.k = HEAD_DIM;
  L[2].i_wk.s = fixture_dummy_buf;

  memset(fixture_kernel_hits, 0, sizeof fixture_kernel_hits);
  attend_rows(&cmd, 2, 1, 4, 0, 0);
  check(fixture_kernel_hits[K_mv_fp8_3] == 1 &&
            fixture_kernel_hits[K_mv_fp8] == 0,
        "ratio-2 attend_rows fuses c_wkv and c_wgate into one dispatch");
  check(fixture_kernel_hits[K_copy_rows] == 2,
        "even-position ratio-2 attend_rows skips dead cstate input copies");

  memset(fixture_kernel_hits, 0, sizeof fixture_kernel_hits);
  attend_rows(&cmd, 2, 1, 5, 0, 0);
  check(fixture_kernel_hits[K_mv_fp8_3] == 1,
        "odd-position ratio-2 attend_rows fuses c_wkv and c_wgate");
  check(fixture_kernel_hits[K_copy_rows] == 4,
        "odd-position ratio-2 attend_rows stages prior row for compression");

  // Small-batch FP8 wo_b outputs fuse hc_post up to MV_HC_POST_MAX_M rows.
  K_hc_post = 10;
  K_mvm_fp8 = 11;
  K_mv_fp8_hc_post = 12;
  K_mvm_fp8_hc_post = 13;
  L[0].wo_b.s = fixture_dummy_buf;

  memset(fixture_kernel_hits, 0, sizeof fixture_kernel_hits);
  linear_hc_post(&cmd, &L[0].wo_b, 1, &OA, 0, OGROUPS * ORANK, &MA, &HS, 0,
                 &H1);
  check(fixture_kernel_hits[K_mv_fp8_hc_post] == 1 &&
            fixture_kernel_hits[K_hc_post] == 0,
        "m=1 FP8 wo_b uses fused mv_fp8_hc_post");

  memset(fixture_kernel_hits, 0, sizeof fixture_kernel_hits);
  linear_hc_post(&cmd, &L[0].wo_b, 2, &OA, 0, OGROUPS * ORANK, &MA, &HS, 0,
                 &H1);
  check(fixture_kernel_hits[K_mvm_fp8_hc_post] == 1 &&
            fixture_kernel_hits[K_hc_post] == 0,
        "m=2 FP8 wo_b uses fused mvm_fp8_hc_post");

  memset(fixture_kernel_hits, 0, sizeof fixture_kernel_hits);
  linear_hc_post(&cmd, &L[0].wo_b, 3, &OA, 0, OGROUPS * ORANK, &MA, &HS, 0,
                 &H1);
  check(fixture_kernel_hits[K_mvm_fp8] == 1 &&
            fixture_kernel_hits[K_hc_post] == 1,
        "m=3 FP8 wo_b falls back to separate mvm_fp8 and hc_post");

  // When every selected expert of a non-final layer is ready, routed_rows
  // commits its GPU work before read-ahead cancellation and prefetching.
  memset(RT.ptr, 0, FEW * 16 * sizeof(int));
  for (int k = 0; k < TOPK; k++) ((int *)RT.ptr)[k] = k;
  fixture_commits = 0;
  fixture_commits_at_cancel = -1;
  fixture_is_ready_val = 1;
  cmd = (GpuCommandBuffer){0};
  routed_rows(&cmd, &(Batch){1, 0, 0}, 0, AHEAD, INFLIGHT, 0, 1);
  check(fixture_commits == 1 && fixture_commits_at_cancel == 1 &&
            cmd.buffer == NULL,
        "ready non-final layer commits routed experts before prefetch work");
  held_release();

  fixture_commits = 0;
  fixture_commits_at_cancel = -1;
  fixture_is_ready_val = 1;
  cmd = (GpuCommandBuffer){0};
  routed_rows(&cmd, &(Batch){1, 0, 0}, LAYERS - 1, AHEAD, INFLIGHT, 0, 1);
  check(fixture_commits == 0 && fixture_commits_at_cancel == 0 &&
            cmd.buffer != NULL,
        "final layer leaves command buffer open for head and draft kernels");
  model_commit(&cmd);
  held_release();

  fixture_commits = 0;
  fixture_commits_at_cancel = -1;
  fixture_is_ready_val = 0;
  cmd = (GpuCommandBuffer){0};
  routed_rows(&cmd, &(Batch){1, 0, 0}, 0, AHEAD, INFLIGHT, 0, 1);
  check(fixture_commits == 0 && fixture_commits_at_cancel == 0 &&
            cmd.buffer != NULL,
        "unready layer cancels stale read-aheads before waiting for reads");
  model_commit(&cmd);
  held_release();
  fixture_is_ready_val = 1;

  // Encoder mode stays serial for small batches up to KERNEL_ROWS and switches
  // to concurrent for multi-chunk verify batches and prefill passes.
  fixture_concurrent_begins = 0;
  prompt_pass = 0;
  verifying = 0;
  cmd = begin_ds_cmd(1);
  check(!cmd.concurrent && fixture_concurrent_begins == 0,
        "m=1 decode keeps serial compute encoder");
  cmd = begin_ds_cmd(KERNEL_ROWS);
  check(!cmd.concurrent && fixture_concurrent_begins == 0,
        "m=KERNEL_ROWS decode keeps serial compute encoder");
  verifying = 1;
  cmd = begin_ds_cmd(KERNEL_ROWS + 1);
  check(cmd.concurrent && fixture_concurrent_begins == 1,
        "multi-chunk verify uses concurrent compute encoder");
  verifying = 0;
  prompt_pass = 1;
  cmd = begin_ds_cmd(4);
  check(cmd.concurrent && fixture_concurrent_begins == 2,
        "prefill pass uses concurrent compute encoder");
  fixture_parallel_begins = 0;
  L[0].sh1.s = fixture_dummy_buf;
  L[0].sh3.s = fixture_dummy_buf;
  work_capacity(4);
  products(&cmd, 2,
           (Prod[]){{&L[0].sh1, &SHG, 0, INTER}, {&L[0].sh3, &SHU, 0, INTER}},
           4, &XQ, 0, DIM, 1);
  check(fixture_parallel_begins == 1 && cmd.parallel_depth == 0,
        "prefill shared-input FP8 products wrap GEMMs in a balanced parallel "
        "group");
  prompt_pass = 0;

  cleanup_fixture();
  check(fixture_live_bytes == 0, "all fixture allocations are released");
  return failures != 0;
}
