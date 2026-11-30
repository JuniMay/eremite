#include "check.h"
#include "base/error.h"
#include "model/deepseek/model.h"
#include <stdlib.h>
#include <string.h>

// Tests that the request workspace releases prompt-sized buffers before
// decoding. Host allocations stand in for Metal buffers; no device or model
// is opened.

static size_t live_bytes, peak_bytes;
static int allocations, pending, unsafe_frees, damaged;
static int cache_clock_advances, cache_maintenance;
static int fixture_gpu_ready;

static Buf fixture_alloc(size_t n) {
  if (n > (32u << 20) || live_bytes + n > (256u << 20))
    die("workspace fixture exceeded its memory limit");
  unsigned char *p = xmalloc(n + 32);
  memset(p, 0xA5, n + 32);
  live_bytes += n;
  if (live_bytes > peak_bytes) peak_bytes = live_bytes;
  allocations++;
  return (Buf){.obj = p, .ptr = p + 16, .size = n};
}

static void fixture_free(Buf *b) {
  if (!b->obj) return;
  unsafe_frees += pending;
  unsigned char *p = b->obj;
  for (int i = 0; i < 16; i++)
    damaged |= p[i] != 0xA5 || p[16 + b->size + i] != 0xA5;
  live_bytes -= b->size;
  free(p);
  *b = (Buf){0};
}

// As gpu_mark_to_free: a buffer stays until the submitted work has finished.
static Buf later[512];
static int nlater;

static void fixture_free_later(Buf *b) {
  if (!b->obj) return;
  if (!pending) {
    fixture_free(b);
    return;
  }
  if (nlater == 512) die("too many deferred frees");
  later[nlater++] = *b;
  *b = (Buf){0};
}

// As gpu_alloc: the model's buffers, whatever their slot.
static Buf fixture_gpu_alloc(Gpu *gpu, MemorySlot *slot, size_t n) {
  (void)gpu, (void)slot;
  return fixture_alloc(n);
}

static void fixture_sync(Gpu *gpu) {
  (void)gpu;
  pending = 0;
  while (nlater) fixture_free(&later[--nlater]);
}

static void fixture_check_finished(Gpu *gpu) { (void)gpu; }

// Returns whether the simulated GPU command buffer has completed.
static int fixture_has_finished(Gpu *gpu, uint64_t number) {
  (void)gpu, (void)number;
  return fixture_gpu_ready;
}

// Returns whether the simulated GPU shared event has reached value.
static int fixture_has_signaled(GpuEvent *ev, uint64_t value) {
  (void)ev, (void)value;
  return fixture_gpu_ready;
}

static GpuEvent *fixture_event_new(Gpu *gpu) {
  (void)gpu;
  return NULL;
}

static void fixture_event_free(GpuEvent *ev) { (void)ev; }

static void fixture_set_prompt_layer(ExpertStore *store, int layer) {
  (void)store, (void)layer;
}

static void fixture_adapt(ExpertStore *store) {
  (void)store, cache_clock_advances++, cache_maintenance++;
}

static void fixture_idle(ExpertStore *store) {
  (void)store, cache_maintenance++;
}

#include "residency_stand_ins.h"
#define gpu_alloc fixture_gpu_alloc
#define gpu_try_alloc_required fixture_gpu_alloc
#define gpu_free fixture_free
#define gpu_mark_to_free fixture_free_later
#define gpu_sync fixture_sync
#define gpu_check_finished fixture_check_finished
#define gpu_has_finished fixture_has_finished
#define gpu_has_signaled fixture_has_signaled
#define gpu_event_new fixture_event_new
#define gpu_event_free fixture_event_free
#define expert_store_age_and_resize fixture_adapt
#define expert_store_resize_when_idle fixture_idle
#define expert_store_set_prompt_layer fixture_set_prompt_layer
#include "model/deepseek/model.c"
#undef gpu_alloc
#undef gpu_try_alloc_required
#undef gpu_free
#undef gpu_mark_to_free
#undef gpu_sync
#undef gpu_check_finished
#undef gpu_has_finished
#undef gpu_has_signaled
#undef gpu_event_new
#undef gpu_event_free
#undef expert_store_age_and_resize
#undef expert_store_resize_when_idle
#undef expert_store_set_prompt_layer

// Context for pass-mode workspace shrinking checks.
typedef struct {
  int allow_resume;
  int small;
} PassFixture;

// Returns whether the paused prefill pass may continue.
static int pass_may_resume(void *context) {
  return ((PassFixture *)context)->allow_resume;
}

// Runs a prompt capacity growth followed by a decode shrink inside one pass.
static void pass_same_shrink_body(void *argument) {
  PassFixture *fx = argument;
  deepseek_pass_begin();
  request_capacity(64);
  check(work_rows == 64, "pass prompt grows shared workspace");
  request_capacity(1);
  check(work_rows == fx->small,
        "same pass decoding releases prompt shared workspace");
  check(Q.size == (size_t)fx->small * HEADS * HEAD_DIM * sizeof(float),
        "same pass decoding releases prompt query workspace");
  deepseek_pass_end();
}

// Grows shared workspace in a prefill pass, yields while another pass decodes,
// then releases its workspace between calls.
static void pass_prefill_yield_body(void *argument) {
  PassFixture *fx = argument;
  deepseek_pass_begin();
  request_capacity(64);
  check(work_rows == 64, "concurrent prefill pass grows shared workspace");
  pass_wait(&(PassWait){pass_may_resume, NULL, fx, PASS_WAIT_OTHER, NULL});
  check(work_rows == 64,
        "shared workspace stays sized while prefill pass is paused");
  deepseek_pass_release();
  check(work_rows == fx->small,
        "pass release shrinks shared workspace when no prefill remains");
  check(pass_work_rows == fx->small && request_rows == fx->small,
        "pass release shrinks per-pass prompt buffers");
  deepseek_pass_end();
}

// Runs decode inside a second pass while a prefill pass is paused.
static void pass_decode_during_prefill_body(void *argument) {
  (void)argument;
  deepseek_pass_begin();
  request_capacity(1);
  check(work_rows == 64,
        "decode pass keeps shared workspace sized for paused prefill pass");
  deepseek_pass_end();
}

// Grows shared workspace in a pass and ends without calling pass_release.
static void pass_end_shrink_body(void *argument) {
  (void)argument;
  deepseek_pass_begin();
  request_capacity(64);
  check(work_rows == 64, "ended prefill pass grows shared workspace");
  deepseek_pass_end();
}

// Yields in model_sync inside a pass so the test can inspect its PassWait.
static void pass_sync_wait_body(void *argument) {
  (void)argument;
  last_committed = 1;
  model_sync();
  last_committed = 0;
}

// Yields in model_wait_signal inside a pass so the test can inspect its wait.
static void pass_signal_wait_body(void *argument) {
  (void)argument;
  model_wait_signal(1);
}

// Creates a pass owning DeepSeek's pass variables for host-only testing.
static Pass *make_test_pass(void (*body)(void *), void *argument) {
  Pass *p = pass_new(body, argument, 1u << 20);
  pass_set_variables(p, pass_own, sizeof pass_own / sizeof *pass_own);
  return p;
}

int main(void) {
  opt.ctx = 4096;
  opt.draft = 1;
  cand_words = 17;
  Q = fixture_alloc(128u * HEADS * HEAD_DIM * sizeof(float));
  O = fixture_alloc(Q.size);
  request_capacity(64);
  size_t prompt_bytes = live_bytes;
  check(request_rows >= 64 && HS.size >= 64u * HC * DIM * STREAM_BYTES,
        "prompt rows fit");
  memset(HS.ptr, 0x19, HS.size);
  pending = 1;
  request_capacity(1);
  check(nlater > 0 && !unsafe_frees,
        "submitted work keeps the prompt buffers until it finishes");
  fixture_sync(NULL);
  size_t decode_bytes = live_bytes;
  // a verify pass's rows (the token and the rewind margin's), or batched rows
  size_t small =
      replay_margin() + 1 > BATCH_ROWS ? replay_margin() + 1 : BATCH_ROWS;
  check(request_rows == (int)small,
        "decoding retains only the small-batch row capacity");
  check(decode_bytes < prompt_bytes, "prompt allocation is released");
  check(HS.size == small * HC * DIM * STREAM_BYTES,
        "residual storage fits every verification row");
  check(CAND.size == small * cand_words * sizeof(uint32_t),
        "candidate masks retain only the rows being served");
  check(Q.size == small * HEADS * HEAD_DIM * sizeof(float),
        "query workspace releases unused prompt rows");
  check(O.size == Q.size,
        "attention output workspace releases unused prompt rows");
  check(XB.size >= 128u * 3 * DIM * 2,
        "matrix input staging also fits the draft history projection");
  check(HS.ptr[0] == 0 && HS.ptr[HS.size - 1] == 0,
        "new residual storage is cleared");
  int before = allocations;
  for (int m = 1; m <= (int)small; m++) request_capacity(m);
  check(allocations == before,
        "switching among decode batch sizes does not reallocate");
  pending = 1;
  request_capacity(32);
  check(request_rows >= 32 && HS.size >= 32u * HC * DIM * STREAM_BYTES,
        "a later prompt grows the workspace");
  check(nlater > 0 && !unsafe_frees,
        "growth also keeps the old buffers until the work finishes");
  fixture_sync(NULL);
  request_capacity(1);
  check(live_bytes == decode_bytes,
        "later decoding releases prompt storage again");
  opt.lookup = VERIFY_DRAFTS;
  request_capacity(1);
  check(request_rows == VERIFY_DRAFTS + 1,
        "context lookup reserves its wider verification capacity");
  before = allocations;
  for (int m = 1; m <= VERIFY_DRAFTS + 1; m++) request_capacity(m);
  check(allocations == before, "wide verification changes do not reallocate");
  check(cache_maintenance > 0,
        "workspace maintenance re-evaluates cache capacity");
  check(cache_clock_advances == 0,
        "workspace maintenance does not advance the cache-use clock");
  fixture_sync(NULL);

  // Pass-mode shrinking: shared workspace follows live passes' peak demand.
  int pass_small =
      replay_margin() + 1 > BATCH_ROWS ? replay_margin() + 1 : BATCH_ROWS;
  PassFixture fx = {.allow_resume = 0, .small = pass_small};
  Pass *p_same = make_test_pass(pass_same_shrink_body, &fx);
  check(pass_resume(p_same) == 1, "same-pass shrink completes");
  pass_free(p_same);
  fixture_sync(NULL);

  Pass *p_pre = make_test_pass(pass_prefill_yield_body, &fx);
  check(pass_resume(p_pre) == 0, "prefill pass yields while active");
  Pass *p_dec = make_test_pass(pass_decode_during_prefill_body, &fx);
  check(pass_resume(p_dec) == 1,
        "decode pass completes during paused prefill pass");
  pass_free(p_dec);
  fx.allow_resume = 1;
  check(pass_resume(p_pre) == 1, "prefill pass completes after resume");
  pass_free(p_pre);
  fixture_sync(NULL);

  Pass *p_end = make_test_pass(pass_end_shrink_body, &fx);
  check(pass_resume(p_end) == 1, "ended prefill pass completes");
  pass_free(p_end);
  check(work_rows == pass_small,
        "ending the last prefill pass shrinks shared workspace");
  fixture_sync(NULL);

  // DeepSeek multi-pass GPU waits yield-poll without a notify callback.
  fixture_gpu_ready = 0;
  Pass *p_sync = make_test_pass(pass_sync_wait_body, NULL);
  check(pass_resume(p_sync) == 0, "model_sync yields while GPU work runs");
  check(pass_waiting_for(p_sync) == PASS_WAIT_GPU,
        "model_sync waits with PASS_WAIT_GPU");
  check(!pass_has_notify(p_sync),
        "model_sync omits notify callback for multi-pass yield-polling");
  fixture_gpu_ready = 1;
  check(pass_resume(p_sync) == 1, "model_sync completes once GPU finishes");
  pass_free(p_sync);

  fixture_gpu_ready = 0;
  Pass *p_sig = make_test_pass(pass_signal_wait_body, NULL);
  check(pass_resume(p_sig) == 0, "model_wait_signal yields before signal");
  check(pass_waiting_for(p_sig) == PASS_WAIT_GPU,
        "model_wait_signal waits with PASS_WAIT_GPU");
  check(!pass_has_notify(p_sig),
        "model_wait_signal omits notify callback for multi-pass yield-polling");
  fixture_gpu_ready = 1;
  check(pass_resume(p_sig) == 1, "model_wait_signal completes once signaled");
  pass_free(p_sig);

  Buf *all[] = {&HS, &MF, &SEL, &CAND, &IMG, &EC[0], &ES[0], &EC[1], &ES[1]};
  for (size_t i = 0; i < sizeof all / sizeof *all; i++) fixture_free(all[i]);
  Buf *work[] = {&H1,  &MA,   &PART, &X,   &XQ, &QA, &QR,    &QRQ, &Q,
                 &O,   &OA,   &AO,   &KV,  &CK, &CS, &LAT,   &IK,  &QI,
                 &IW,  &SC,   &GL,   &GP,  &RT, &PR, &SHG,   &SHU, &SHH,
                 &SHO, &EROW, &EX,   &EKV, &MH, &YK, &TILES, &XH,  &MHH,
                 &XB,  &PTOK, &PW,   &TP,  &WIN};
  for (size_t i = 0; i < sizeof work / sizeof *work; i++) fixture_free(work[i]);
  check(!live_bytes, "all host allocations are released");
  check(!damaged, "buffer guards are intact");
  printf("prompt %zu, decode %zu, peak %zu bytes\n", prompt_bytes, decode_bytes,
         peak_bytes);
  return failures != 0;
}
