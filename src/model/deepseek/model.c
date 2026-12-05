#include "model/deepseek/model.h"
#include "base/clock.h"
#include "base/error.h"
#include "base/file.h"
#include "base/json.h"
#include "base/shutdown.h"
#include "engine/gguf.h"
#include "engine/io.h"
#include "engine/kv_pages.h"
#include "engine/memory.h"
#include "engine/pass.h"
#include "engine/state_growth.h"
#include "engine/tokenizer.h"
#include "engine/weights.h"
#include "gpu/gpu.h"
#include "kernels/library.h"
#include "model/deepseek/engram.h"
#include "model/deepseek/image.h"
#include "model/deepseek/prefill.h"
#include "platform/threads.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// DeepSeek-V4.1-Flash: weights, state and the forward pass.
//
// The forward pass runs a batch of consecutive token rows through one layer
// at a time: one row when decoding, up to MB rows of a prompt.
//
// A decoded token's layer runs as two command buffers. The front holds the
// attention, the FFN's hyper-connection mix and the router, which signals the
// CPU, then the shared expert. The CPU reads the routing, brings the routed
// experts into the cache, starts reading the experts predicted for the next
// layer and encodes the routed experts. The next layer's front is committed
// before that and waits in the queue behind them.
//
// A prompt runs layer by layer over all of its rows, so that each expert is
// read from the SSD at most once per prompt; its routed experts run as
// grouped products over the (token, expert) pairs.

// The GPU that the model runs on.
static Gpu *gpu;
// The model's workspace slot, from its loader, and its slot for state memory.
static MemorySlot *work_slot, state_slot;
// Keeps the GPU's clock up while decoding waits for expert reads.
static GpuClockKeeper *clock_keeper;
// The event that the model's command buffers signal. Each pass has its own.
static GpuEvent *event;
// The number of the last command buffer that the running pass committed, or
// that was committed outside passes; 0 for none. Each pass has its own.
static uint64_t last_committed;
// Passes with GPU work besides the running one, which the engine sets.
static int other_passes;
// The seconds that the last wait for a layer's expert reads took, per read.
static double read_wait_per_read;

// Returns a resident buffer of size bytes, counted in the workspace slot.
static Buf resident_alloc(size_t size) {
  Buf b = gpu_alloc(gpu, work_slot, size);
  gpu_set_resident(&b, 1);
  gpu_commit_residency(gpu);
  return b;
}

// Returns a resident buffer of size bytes, counted in the state slot.
static Buf state_alloc(size_t size) {
  Buf b = gpu_alloc(gpu, &state_slot, size);
  gpu_set_resident(&b, 1);
  gpu_commit_residency(gpu);
  return b;
}

// Commits the command buffer, and records it as the running pass's last one,
// which the pass's syncs wait for.
static void model_commit(GpuCommandBuffer *c) {
  last_committed = c->number;
  gpu_commit(c);
}

// Whether the command buffer numbered number has finished, and a wait for it:
// a pass's wait carries the number, since last_committed holds the values of
// whichever pass runs.
static int committed_finished(void *number) {
  return gpu_has_finished(gpu, (uint64_t)(uintptr_t)number);
}

static void committed_wait(void *number) {
  gpu_wait_until_finished(gpu, (uint64_t)(uintptr_t)number);
}

// Waits for the GPU work that the running pass committed. Inside a pass, it
// yields until that work has finished, so that the engine runs other passes
// meanwhile. Outside passes, it waits for all GPU work.
static void model_sync(void) {
  if (!pass_current()) {
    gpu_sync(gpu);
    return;
  }
  if (last_committed)
    pass_wait(&(PassWait){committed_finished, committed_wait,
                          (void *)(uintptr_t)last_committed, PASS_WAIT_GPU,
                          NULL});
  gpu_check_finished(gpu);
}

// An event and a value, for a pass's wait for the signal.
typedef struct {
  GpuEvent *event;
  uint64_t value;
} SignalWait;

static int signal_ready(void *context) {
  const SignalWait *wait = context;
  return gpu_has_signaled(wait->event, wait->value);
}

static void signal_block(void *context) {
  const SignalWait *wait = context;
  gpu_wait_signal(wait->event, wait->value);
}

// Waits until the GPU has signaled value on the running pass's event: inside a
// pass, by yielding.
static void model_wait_signal(uint64_t value) {
  SignalWait wait = {event, value};
  if (pass_current())
    pass_wait(
        &(PassWait){signal_ready, signal_block, &wait, PASS_WAIT_GPU, NULL});
  else
    signal_block(&wait);
}

// Keeps the GPU's clock up for about seconds, unless other passes have GPU
// work, which keeps the clock up already.
static void keep_clock(double seconds) {
  if (other_passes <= 0) gpu_keep_clock_up(clock_keeper, seconds);
}

// Before a pass yields: ends the program if a command buffer begun in the
// queue is still open, since it would hold back every command buffer begun
// after it, those of the other passes too.
static void before_yield(void) {
  if (gpu_count_uncommitted_in_queue(gpu))
    die("a pass yields with a command buffer open in the queue");
}

static Engram ngram;
static TensorIndex *checkpoint;
static WeightGroup *core_weights, *vision_weights, *weight_group;
static Buf image_markers[3];
static int model_buffers_ready;
static uint64_t resizable_bytes(void);

typedef struct {
  Buf w, s;
  int n, k, group;
} Lin;  // s.obj is null for BF16 weights; group: rows
        // per input slice (wo_a)

typedef struct {
  // src: the KV source whose rows it reads.
  int ratio, kv_source, index_source, src;
  Lin wq_a, wq_b, wkv, wo_a, wo_b, gate, sh1, sh2, sh3;
  // bias_vl: inside image spans.
  Buf attn_norm, ffn_norm, q_norm, kv_norm, sink, gate_bias, gate_bias_vl;
  Buf hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base,
      hc_ffn_scale;
  // Compressor, indexer.
  Lin c_wkv, c_wgate, i_wq_b, i_wproj, i_wk;
  Buf c_norm, i_knorm;
  // Engram.
  Lin e_wkv;
  Buf e_qk;
  Tensor e_codes, e_scales;
  // Window keys [RING][512] in BF16, row p % RING.
  Buf ring;
  // KV sources: compressor rows [PENDING][512] x 2 (FP32), plus byte offsets
  // and paging geometry of this layer's compressed-row and index-key slices
  // inside each shared KvPage.
  Buf cstate;
  size_t comp_off, key_off;
  uint32_t kv_page_shift, kv_page_rows;
} Layer;

static Layer L[LAYERS];
static Layer D[DRAFTS];  // the DSpark stages; ring: the main model's keys
                         // (DSparkAttention's main_kv)
static Lin head, main_proj;
static Buf main_norm, draft_norm, markov_embed, markov_head;
static Buf final_norm, cs_base, cs_comp;
static Tensor embed_t;
static Options opt;
static int verifying;

// The rewind margin (deepseek_rewind_margin): REWIND, or the most rows a verify
// pass writes after its token, when --draft or --lookup asks for more.
static int replay_margin(void) {
  int m = REWIND;
  if (opt.draft > m) m = opt.draft;
  if (opt.lookup > m) m = opt.lookup;
  return m;
}

// A prompt's rows run the prefill kernels however many rows a batch has, so
// that a row's result does not depend on where the prefill that computes it
// starts: decoded rows (one, or a verify pass's) run the decode kernels.
static int prompt_pass;

static int small_rows(int m) {
  return !prompt_pass &&
         (m <= BATCH_ROWS || (verifying && m <= VERIFY_DRAFTS + 1));
}

static int prefill_prune_active, prefill_prune_end;

static uint32_t ced_first;
static int ced_active, ced_compact;
static DeepSeekForwardInfo forward_info;
// Replay state (deepseek_prefill's exact or CED bounded replay): replay_keep
// is the branch point whose already-copied compressed rows and index keys stay
// untouched so shared CoW prefix pages before it never split. Under bounded
// replay (CED), every layer's window is also cut off at bounded_first.
static int bounded, replaying;
static uint32_t bounded_first, replay_keep;

// The first position a row's window reads: CED's decoder layers from
// ced_first, every layer of a bounded replay from bounded_first.
static uint32_t window_lower(int layer, uint32_t pos) {
  uint32_t ced = ced_active && layer >= 20 && pos >= ced_first ? ced_first : 0;
  return bounded && bounded_first > ced ? bounded_first : ced;
}

#ifdef EREMITE_CED_CHECK
// The research tool selects a full-shape decoder SWA mask or compact execution.
// The retained tool owns these settings and observes routing after GPU
// completion.
static uint32_t ced_check_first;
static int ced_check_layer = 20, ced_check_compact;
static void ced_check_routes(int layer, int row, int rows, const int *routes);
#endif

// Rows of a prompt batch. A batch groups its (row, expert) pairs by expert
// into tiles, and each tile decodes its expert's weights once, so larger
// batches fill tiles better. Batch boundaries change no result.
static constexpr int MB = 8192;
// Dependency-pruned prefill keeps or skips decoder rows in groups of this
// many (prefill_prune_plan's block), independently of MB.
static constexpr int PRUNE_ROWS = 256;
// A layer whose next layer takes more rows than this reads all of the next
// layer's experts ahead: so many rows choose nearly every expert.
static constexpr int BULK_ROWS = 4096;
// The most rows the one-row kernels' multi-row forms (products, the head)
// take at once.
static constexpr int KERNEL_ROWS = 8;

// Opens a concurrent compute command buffer for prefill and multi-chunk small
// batches, keeping short serial decode chains on a serial encoder.
static GpuCommandBuffer begin_ds_cmd(int m) {
  return (!small_rows(m) || m > KERNEL_ROWS) ? gpu_begin_concurrent(gpu)
                                             : gpu_begin(gpu);
}

// Opens a detached command buffer matching the encoder mode of begin_ds_cmd.
static GpuCommandBuffer begin_ds_detached(int m) {
  return (!small_rows(m) || m > KERNEL_ROWS)
             ? gpu_begin_detached_concurrent(gpu)
             : gpu_begin_detached(gpu);
}

// The first of the layers whose attention input the draft reads.
static constexpr int TARGET = 37;
// A layer's window keys are a ring of RING rows (row p % RING), and a KV
// source keeps the compressor rows of its last PENDING positions (row p %
// PENDING). Beyond the window the ring keeps the rewind margin's rows, so
// that the rows a verify pass writes after the tokens it keeps (rejected
// drafts or proposals) do not overwrite rows later positions read, and so
// that a state can continue up to the margin before its end. A ratio-2
// compressor that continues at a position reads the two rows before it:
// PENDING exceeds the margin by at least two.
#define RING (WINDOW + replay_margin())
#define PENDING (replay_margin() + 2 > 16 ? 32 : 16)
// Experts predicted per row for the next layer.
static constexpr int PREDICT = 16;
// The most rows a decoded row attends.
static constexpr int ATT_ROWS = WINDOW + IDX_TOPK;
// The most target verification rows.
static constexpr int FEW = VERIFY_DRAFTS + 1;
// The chunks of ATT_ROWS rows, of 64 rows each, as the kernels' ATT_CHUNK.
static constexpr int ATT_CHUNKS = ATT_ROWS / 64;
static constexpr double GiB = 1024.0 * 1024 * 1024;

// Per row of the request (prompt rows, or row 0 when decoding): the streams,
// the FFN mixes and the index selections.
static Buf HS, MF, SEL;

// Diagnostics retain their FP32 wire format while inference stores BF16.
// Callers consume this model-thread-owned scratch before the next call.
static const float *stream_floats(const Buf *b, size_t first, size_t count) {
  static float *values;
  static size_t capacity;
  if (count > capacity) {
    memory_host_free(work_slot, values);
    values = memory_host_alloc_required(work_slot, count * sizeof *values);
    capacity = count;
  }
  const uint16_t *source = (const uint16_t *)b->ptr + first;
  for (size_t i = 0; i < count; i++) {
    uint32_t bits = (uint32_t)source[i] << 16;
    memcpy(values + i, &bits, sizeof bits);
  }
  return values;
}

static Buf
    IMG;  // per row: 1 inside an image span (a negative token), set by prefill
static int request_rows;
static int work_rows;
float *all_logits;  // when set, prefill writes every row's logits here
// BF16 rows for the matrix units: a product's input for mm_fp8 (x_bf16), up
// to MB rows, padded to 128, of up to XB_K values; or the queries with RoPE
// of up to QB_ROWS rows for attend_m (q_rope).
static constexpr int XB_K = 8192, QB_ROWS = 512;
static_assert(QB_ROWS * HEADS * HEAD_DIM <= (MB + 128) * XB_K,
              "XB holds QB_ROWS rows of queries");
static Buf XB;
// Per row of a batch.
static Buf H1, MA, PART, X, XQ, QA, QR, QRQ, Q, O, OA, AO, KV, CK, CS, LAT, IK,
    QI, IW, SC, GL, RT, PR;
// The index scores of up to sc_rows rows at once (SC), and each row's
// candidate blocks (CAND, cand_words 32-bit words per prompt row).
static Buf CAND;
static int sc_rows, cand_words;
static Buf SHG, SHU, SHH, SHO, EROW, EC[2], ES[2], EX, EKV, MH, YK, TILES, PTOK,
    PW, TP, WIN, ETAB, logits;
// The draft: main_hidden rows (3 x 5120, of up to WINDOW positions), main_x,
// the drafted rows' streams, mixes, keys, logits, tokens and embeddings.
static Buf MAINH, MXA, MXN, MXQ, DHS, DMF, BLK, DSEL, DLOG, DTOK, DEROW;
// The residual prediction's input row, and this layer's top experts it
// predicts: KEEP when decoding (PC), PREDICT for the routes trace (PT).
static Buf XP, PT, PC, GP, GPR;  // GP: predicted logits, so that GL keeps the
                                 // router's; GPR: the residual's
// A decoded row's attention: scores, chunk maxima and chunk parts (see
// attend_one). Sized for FEW rows so multi-row decode and verify batch them.
static Buf ASC, AMAX, APART;
// Per-layer batched attention target descriptors, window target descriptors,
// GPU-side resident expert routing copies, and indirect dispatch arguments.
static Buf ATGT, KWTGT, FAST_RT, INDIRECT;
// Global cached GPU address tables for resident layers [CACHE_LAYERS][EXPERTS].
static Buf LAYER_ADDRS;
// Slot-mapping generation at which each layer's LAYER_ADDRS table was built.
static uint64_t layer_addr_gen[CACHE_LAYERS];
static Buf PARTS;  // decoded rows' experts' down products, row r's at 8 DIM r,
                   // of expert e at 8 i + e

static int K_mm_fp8, K_mm_bf16, K_mv_fp8, K_mv_bf16, K_mvm_fp8, K_mvm_fp8_8,
    K_mvm_bf16, K_mv_fp8_3, K_mv_bf16_3, K_mvm_fp8_3, K_mvm_fp8_8_3,
    K_mvm_bf16_3, K_mv_fp8_hc_post, K_mvm_fp8_hc_post, K_moe_up, K_moe_down,
    K_moe_up_g, K_moe_down_g, K_moe_up_m, K_moe_up_m_q, K_moe_down_m,
    K_gg_gather, K_act_quant_h, K_gather_mxfp4, K_act_quant_mxfp4,
    K_moe_combine, K_moe_parts, K_moe_parts_m, K_resolve_experts_row,
    K_resolve_expert_groups, K_act_quant, K_embed, K_rmsnorm, K_hc_mix,
    K_hc_pre_norm, K_hc_post, K_swiglu, K_kv_window, K_kv_window_batch,
    K_compress, K_index_key, K_index_score, K_index_topk, K_attend_scores,
    K_attend_values, K_attend_combine, K_attend_scores_batch,
    K_attend_values_batch, K_attend_combine_batch, K_attn_out, K_attn_out_batch,
    K_route, K_engram_rows, K_engram_gate, K_copy_rows, K_copy_keys, K_attend_m,
    K_hc_mean, K_markov, K_argmax, K_cand_topk, K_x_bf16, K_q_rope, K_vit_bias,
    K_vit_norm, K_vit_rope, K_vit_heads, K_vit_attn, K_vit_swiglu, K_vit_add,
    K_vit_unfold;

static uint64_t dense_bytes;
// The least memory that a full prompt pass needs, as the last load noted it.
static uint64_t required_bytes;
static void note_required_bytes(void);
static size_t saved_bytes(void);
static void base_state(void);
static void state_prepare_write(State *s, int pos, int count);
// With --packed-state-rows, a state keeps its compressed rows and index keys
// packed, as the reference quantizes them: a row's E2M1 codes, two to a byte,
// then its scales. A packed compressed row holds 512 codes and an E4M3 scale
// for every 16 of them; a packed index key holds 128 codes and an E8M0 scale,
// a power of two, for every 32. Otherwise they are BF16, which holds each of
// those values exactly.
static constexpr int PACKED_COMP_ROW_BYTES = HEAD_DIM / 2 + HEAD_DIM / 16,
                     PACKED_KEY_ROW_BYTES = IDX_DIM / 2 + IDX_DIM / 32;
// Page-table growth parameters (in pages of DS_KV_PAGE_TOKENS positions).
static constexpr int KV_TABLE_START_PAGES = 64, KV_TABLE_MAX_GROW_PAGES = 1024,
                     KV_TABLE_ALIGN_PAGES = 64;

// The bytes of a state's compressed row, in the form the options set.
static int comp_row_bytes(void) {
  return opt.deepseek.packed_state_rows ? PACKED_COMP_ROW_BYTES : HEAD_DIM * 2;
}

// The bytes of a state's index key, in the form the options set.
static int key_row_bytes(void) {
  return opt.deepseek.packed_state_rows ? PACKED_KEY_ROW_BYTES : IDX_DIM * 2;
}

struct State {
  Buf ring[LAYERS], cstate[LAYERS], dring[DRAFTS];
  KvPageTable kv;
  int32_t history[3];
  // The rolling rows deepseek_save_rewind_point copied, for
  // deepseek_restore_rewind_point.
  char *saved;
};

static State *active;  // the state the layers work on

// A state's rolling part at one position: the rows that later positions
// overwrite (every window ring, the compressor rows, the draft rings) and
// the Engram history, in save_rows' layout (see deepseek_snapshot_take).
struct Snapshot {
  // The position the state continues at.
  int pos;
  // The last layer whose rows it holds: LAYERS - 1, or 20 (CED's encoder-only
  // capture).
  int extent;
  // saved_bytes().
  char *rows;
  // The logits pos's token is sampled from, or null.
  float *logits;
};

typedef struct {
  int at, encoder_only, tap_first;
  uint8_t captured[LAYERS];
  char *ring[LAYERS], *cstate[LAYERS], *dring[DRAFTS], *history;
} PrefixCapture;

static PrefixCapture prefix_capture = {.at = -1};
static Buf prefix_taps, prefix_drings[DRAFTS];

// --experts: the 40 layers' routed experts from GGUF files in llama.cpp's
// layout, all of a layer's experts' rows of w1, w3 and w2 in one tensor each
// (ffn_gate_exps, ffn_up_exps, ffn_down_exps), in one of the codes of
// gguf.metal; the DSpark stages keep the checkpoint's. gk: a layer's kernels
// for its codes (gk[l].up 0: the checkpoint's MXFP4).
static const struct {
  int type;
  uint32_t bytes;
  const char *k[6];
} gg_codes[] = {{GG_Q2_K,
                 84,
                 {"gg_up_q2_k", "gg_down_q2_k", "gg_up_g_q2_k",
                  "gg_down_g_q2_k", "gg_up_m_q2_k", "gg_down_m_q2_k"}},
                {GG_IQ2_XXS,
                 66,
                 {"gg_up_iq2_xxs", "gg_down_iq2_xxs", "gg_up_g_iq2_xxs",
                  "gg_down_g_iq2_xxs", "gg_up_m_iq2_xxs", "gg_down_m_iq2_xxs"}},
                {GG_IQ2_XS,
                 74,
                 {"gg_up_iq2_xs", "gg_down_iq2_xs", "gg_up_g_iq2_xs",
                  "gg_down_g_iq2_xs", "gg_up_m_iq2_xs", "gg_down_m_iq2_xs"}},
                {GG_IQ2_S,
                 82,
                 {"gg_up_iq2_s", "gg_down_iq2_s", "gg_up_g_iq2_s",
                  "gg_down_g_iq2_s", "gg_up_m_iq2_s", "gg_down_m_iq2_s"}},
                {GG_IQ3_XXS,
                 98,
                 {"gg_up_iq3_xxs", "gg_down_iq3_xxs", "gg_up_g_iq3_xxs",
                  "gg_down_g_iq3_xxs", "gg_up_m_iq3_xxs", "gg_down_m_iq3_xxs"}},
                {GG_IQ1_S,
                 50,
                 {"gg_up_iq1_s", "gg_down_iq1_s", "gg_up_g_iq1_s",
                  "gg_down_g_iq1_s", "gg_up_m_iq1_s", "gg_down_m_iq1_s"}},
                {GG_IQ1_M,
                 56,
                 {"gg_up_iq1_m", "gg_down_iq1_m", "gg_up_g_iq1_m",
                  "gg_down_g_iq1_m", "gg_up_m_iq1_m", "gg_down_m_iq1_m"}}};

static constexpr int GG_CODES = sizeof gg_codes / sizeof gg_codes[0];

static struct {
  int up, down, up_g, down_g, up_m, down_m;
} gk[LAYERS];

// The routed experts' bytes in the files, which the expert store reads
// (deepseek_expert_store_new): the GGUF rows (gguf_experts), else the MXFP4
// codes and scales (deepseek_mxfp4_spans).
FileSpan expert_span[CACHE_LAYERS][EXPERTS][3];
int expert_spans[CACHE_LAYERS];
static ExpertStore *experts_store;  // the routed experts in memory

static ExpertStoreCounts *expert_stats(void) {
  return expert_store_counts(experts_store);
}

static Buf head_q6;  // the GGUF file's output head in Q6_K, if it has one: used
                     // instead of the checkpoint's
static int K_gg_head1, K_gg_head4, K_gg_head8;
// A prompt batch's pairs' rows of XQ and MH, in pair order. Native MXFP4
// keeps half values multiplied by 128; GGUF keeps unscaled half values.
static Buf XH, MHH;
static Buf *const work_buffers[] = {
    &H1,    &MA, &PART, &X,   &XQ,   &QA,  &QR,   &QRQ, &Q,   &O,  &OA,
    &AO,    &KV, &CK,   &CS,  &LAT,  &IK,  &QI,   &IW,  &SC,  &GL, &GP,
    &RT,    &PR, &SHG,  &SHU, &SHH,  &SHO, &EROW, &EX,  &EKV, &MH, &YK,
    &TILES, &XH, &MHH,  &XB,  &PTOK, &PW,  &TP,   &WIN};
// Those that live across a wait within a layer, or that the CPU fills for
// GPU work still queued, are each pass's own; the others hold data only
// within one stretch of GPU work, and passes share them. pass_work_rows: the
// rows of a pass's own, as work_rows of the shared ones.
static Buf *const pass_work_buffers[] = {&H1, &XQ,   &SHO,   &RT,   &GL, &GP,
                                         &PR, &EROW, &TILES, &PTOK, &PW, &TP};
static int pass_work_rows;

static int is_pass_work(const Buf *b) {
  for (size_t i = 0; i < sizeof pass_work_buffers / sizeof *pass_work_buffers;
       i++)
    if (pass_work_buffers[i] == b) return 1;
  return 0;
}

static void gguf_experts(const char *path) {
  static const char *mat[3] = {"gate", "up", "down"};  // w1, w3, w2
  GgufFiles *files = gguf_files_new();
  gguf_files_add(files, path);
  for (int l = 0; l < LAYERS; l++) {
    int code[3];
    for (int k = 0; k < 3; k++) {
      char name[64];
      snprintf(name, sizeof name, "blk.%d.ffn_%s_exps.weight", l, mat[k]);
      GgufTensor t;
      if (!gguf_files_find(files, name, &t))
        die("%s: no tensor %s", path, name);
      uint64_t in = k < 2 ? DIM : INTER, out = k < 2 ? INTER : DIM;
      int c = 0;
      while (c < GG_CODES && gg_codes[c].type != t.type) c++;
      if (c == GG_CODES)
        die("%s: %s is in ggml type %d, which this engine does not decode",
            path, name, t.type);
      if (t.ne[0] != in || t.ne[1] != out || t.ne[2] != EXPERTS)
        die("%s: %s is not [%llu, %llu, %d]", path, name, in, out, EXPERTS);
      uint64_t len = out * (in / 256) * gg_codes[c].bytes;
      uint64_t total_len = 0;
      if (__builtin_mul_overflow((uint64_t)EXPERTS, len, &total_len) ||
          !gguf_tensor_fits(&t, total_len))
        die("%s: %s extends past end of file", path, name);
      for (int e = 0; e < EXPERTS; e++)
        expert_span[l][e][k] = (FileSpan){t.fd, t.off + e * len, len};
      code[k] = c;
    }
    if (code[0] != code[1])
      die("%s: layer %d's w1 and w3 are in different codes", path, l);
    expert_spans[l] = 3;
    gk[l].up = gpu_find_kernel(gpu, gg_codes[code[0]].k[0]),
    gk[l].down = gpu_find_kernel(gpu, gg_codes[code[2]].k[1]);
    gk[l].up_g = gpu_find_kernel(gpu, gg_codes[code[0]].k[2]),
    gk[l].down_g = gpu_find_kernel(gpu, gg_codes[code[2]].k[3]);
    gk[l].up_m = gpu_find_kernel(gpu, gg_codes[code[0]].k[4]),
    gk[l].down_m = gpu_find_kernel(gpu, gg_codes[code[2]].k[5]);
  }
  // A Q6_K output head, if the set has one.
  GgufTensor h;
  if (gguf_files_find(files, "output.weight", &h) && h.type == GG_Q6_K &&
      h.ne[0] == DIM && h.ne[1] == VOCAB) {
    uint64_t len = (uint64_t)VOCAB * (DIM / 256) * 210;
    if (!gguf_tensor_fits(&h, len))
      die("%s: output.weight extends past end of file", path);
    weight_group_remove(core_weights, &head.w);
    weight_group_add_tensor(core_weights, &head_q6,
                            (Tensor){.fd = h.fd, .off = h.off, .size = len}, 1);
    K_gg_head1 = gpu_find_kernel(gpu, "gg_head1");
    K_gg_head4 = gpu_find_kernel(gpu, "gg_head4");
    K_gg_head8 = gpu_find_kernel(gpu, "gg_head8");
  }
  gguf_files_free(files);
}

static void load(Buf *target, Tensor tensor) {
  weight_group_add_tensor(weight_group, target, tensor, 1);
}

static void vec(Buf *target, Tensor tensor) {
  weight_group_add_vector(weight_group, target, tensor, 0, 0);
}

static void lin(Lin *line, const char *stem) {
  char name[256];
  snprintf(name, sizeof name, "%s.weight", stem);
  Tensor tensor = tensor_index_get(checkpoint, "%s", name);
  *line = (Lin){.n = (int)tensor.shape[0], .k = (int)tensor.shape[1]};
  load(&line->w, tensor);
  if (tensor.dtype == '8') {
    snprintf(name, sizeof name, "%s.scale", stem);
    load(&line->s, tensor_index_get(checkpoint, "%s", name));
  }
}

static Buf zeros(size_t n) {
  Buf b = resident_alloc(n);
  memset(b.ptr, 0, n);
  return b;
}

// Temporary layer buffers grow for prefill and shrink for small forward
// passes. Persistent KV, logits, request rows and draft history are separate.
// pass_part: the buffers each pass has of its own, or the shared ones.
static uint64_t work_plan(int rows, int allocate, int pass_part) {
  uint64_t bytes = 0;
#define W(buffer, amount)                                                      \
  do {                                                                         \
    if (pass_part) break;                                                      \
    size_t size = (amount);                                                    \
    bytes += gpu_round_up_to_pages(size);                                      \
    if (allocate) buffer = zeros(size);                                        \
  } while (0)
#define P(buffer, amount)                                                      \
  do {                                                                         \
    if (!pass_part) break;                                                     \
    size_t size = (amount);                                                    \
    bytes += gpu_round_up_to_pages(size);                                      \
    if (allocate) buffer = zeros(size);                                        \
  } while (0)
  size_t m = (size_t)rows, p = m * TOPK;
  P(H1, m * HC * DIM * STREAM_BYTES);
  W(MA, m * MIX * 4);
  W(PART, m * 400 * 4);
  W(X, m * DIM * 4);
  P(XQ, m * DIM * 4);
  W(QA, m * QRANK * 4);
  W(QR, m * QRANK * 4);
  W(QRQ, m * QRANK * 4);
  W(Q, m * HEADS * HEAD_DIM * 4);
  W(O, m * HEADS * HEAD_DIM * 4);
  W(OA, m * OGROUPS * ORANK * 4);
  W(AO, m * DIM * 4);
  W(KV, m * HEAD_DIM * 4);
  W(CK, (m + 2) * HEAD_DIM * 4);
  W(CS, (m + 2) * HEAD_DIM * 4);
  W(LAT, m * HEAD_DIM * 4);
  W(IK, m * IDX_DIM * 4);
  W(QI, m * IDX_HEADS * IDX_DIM * 4);
  W(IW, m * IDX_HEADS * 4);
  int score_rows = (int)((256u << 20) / ((size_t)opt.ctx * 4));
  if (score_rows > rows) score_rows = rows;
  if (score_rows < 1) score_rows = 1;
  W(SC, (size_t)score_rows * opt.ctx * 4);
  size_t predicted = m > 2 * FEW ? m : 2 * FEW;
  size_t routed = m;
  P(GL, m * EXPERTS * 4);
  P(GP, predicted * EXPERTS * 4);
  P(RT, routed * 16 * 4);
  P(PR, (routed > predicted ? routed : predicted) * PREDICT * 4);
  W(SHG, m * INTER * 4);
  W(SHU, m * INTER * 4);
  W(SHH, m * INTER * 4);
  P(SHO, m * DIM * 4);
  P(EROW, m * DIM * 2);
  W(EX, m * ENGRAM_ROWS * ENGRAM_DIM * 4);
  W(EKV, m * (HC + 1) * DIM * 4);
  size_t mh_rows = m < (size_t)FEW ? m : (size_t)FEW;
  W(MH, mh_rows * TOPK * INTER * 4);
  W(YK, p * DIM * 4);
  P(TILES, (p / 32 + EXPERTS) * 32);
  W(XH, (p + 64) * DIM * 2);
  W(MHH, (p + 64) * INTER * 2);
  size_t matrix = ((m + 127) / 128) * 128 * XB_K * 2;
  size_t queries = (m < QB_ROWS ? m : QB_ROWS) * HEADS * HEAD_DIM * 2;
  size_t draft = opt.draft ? 128u * 3 * DIM * 2 : 0;
  size_t xb = matrix > queries ? matrix : queries;
  W(XB, xb > draft ? xb : draft);
  P(PTOK, p * 4);
  P(PW, p * 4);
  P(TP, p * 4);
  W(WIN, (m + WINDOW) * HEAD_DIM * 2);
  if (allocate && !pass_part) sc_rows = score_rows;
#undef W
#undef P
  return bytes;
}

static uint64_t work_bytes(int rows) {
  return work_plan(rows, 0, 0) + work_plan(rows, 0, 1);
}

// Shared workspace row demand of one active pass.
typedef struct {
  // Pass owning this demand entry.
  const Pass *pass;
  // Rows currently needed by this pass in shared work buffers.
  int rows;
} PassWorkDemand;

// Active passes' shared workspace demands.
static PassWorkDemand *pass_work_demands;
// Number of active entries in pass_work_demands.
static int pass_work_demand_count;
// Allocated capacity of pass_work_demands.
static int pass_work_demand_cap;
// Shared workspace row demand of callers outside any pass.
static int outer_work_demand;

// Returns the minimum workspace row count that fits decode, verify, and batch
// passes without reallocating between small steps.
static int small_work_rows(void) {
  int small = replay_margin() + 1;
  return small > BATCH_ROWS ? small : BATCH_ROWS;
}

// Records the shared workspace row demand for pass, or clears it when rows <=
// 0.
static void set_shared_work_demand(const Pass *pass, int rows) {
  if (!pass) {
    outer_work_demand = rows;
    return;
  }
  for (int i = 0; i < pass_work_demand_count; i++) {
    if (pass_work_demands[i].pass != pass) continue;
    if (rows <= 0)
      pass_work_demands[i] = pass_work_demands[--pass_work_demand_count];
    else
      pass_work_demands[i].rows = rows;
    return;
  }
  if (rows <= 0) return;
  if (pass_work_demand_count == pass_work_demand_cap) {
    static constexpr int INITIAL_DEMAND_CAP = 8;
    int next =
        pass_work_demand_cap ? pass_work_demand_cap * 2 : INITIAL_DEMAND_CAP;
    PassWorkDemand *grown =
        realloc(pass_work_demands, (size_t)next * sizeof *pass_work_demands);
    if (!grown) die("out of memory");
    pass_work_demands = grown;
    pass_work_demand_cap = next;
  }
  pass_work_demands[pass_work_demand_count++] =
      (PassWorkDemand){.pass = pass, .rows = rows};
}

// Returns the peak shared workspace row count needed across all active passes
// and outer callers, at least small.
static int shared_work_target(int small) {
  int target = outer_work_demand > small ? outer_work_demand : small;
  for (int i = 0; i < pass_work_demand_count; i++)
    if (pass_work_demands[i].rows > target) target = pass_work_demands[i].rows;
  return target;
}

// Resizes shared work buffers to target rows when growing, when returning to
// small, or when force_shrink requests reclaiming space after a pass ends.
static void resize_shared_work(int target, int small, int force_shrink) {
  if (target <= work_rows &&
      !(target < work_rows && (target == small || force_shrink)))
    return;
  int resize_cache = work_rows != 0;
  for (size_t i = 0; i < sizeof work_buffers / sizeof *work_buffers; i++)
    if (!is_pass_work(work_buffers[i])) gpu_mark_to_free(work_buffers[i]);
  work_plan(target, 1, 0);
  work_rows = target;
  if (resize_cache)
    expert_store_resize_when_idle(
        experts_store);  // capacity maintenance does not represent
                         // another token or pass
}

// Sizes the current pass's work buffers and the shared work buffers to follow
// the peak demand across all live passes.
static void work_capacity(int rows) {
  int small = small_work_rows();
  if (rows > MB) rows = MB;
  if (rows < small) rows = small;
  if (rows > pass_work_rows || (rows == small && pass_work_rows > small)) {
    for (size_t i = 0; i < sizeof pass_work_buffers / sizeof *pass_work_buffers;
         i++)
      gpu_mark_to_free(pass_work_buffers[i]);
    work_plan(rows, 1, 1);
    pass_work_rows = rows;
  }
  set_shared_work_demand(pass_current(), rows);
  int target = shared_work_target(small);
  resize_shared_work(target, small, 0);
}

// RoPE angles: (cos, sin) for 32 frequencies per position; YaRN for the
// compressed layers, as precompute_freqs_cis computes them in FP32.
static Buf rope_table(int ctx, double base, int yarn) {
  float freq[32];
  for (int i = 0; i < 32; i++)
    freq[i] = 1.0f / powf((float)base, (float)(2 * i) / 64.0f);
  if (yarn) {
    double c32 = 64 * log(65536 / (32 * 2 * M_PI)) / (2 * log(base));
    double c1 = 64 * log(65536 / (1 * 2 * M_PI)) / (2 * log(base));
    double low = fmax(floor(c32), 0), high = fmin(ceil(c1), 63);
    for (int i = 0; i < 32; i++) {
      float ramp =
          fminf(fmaxf((float)((i - low) / fmax(high - low, 1e-3)), 0), 1);
      float smooth = 1 - ramp;
      freq[i] = freq[i] / 16 * (1 - smooth) + freq[i] * smooth;
    }
  }
  Buf b = resident_alloc((size_t)ctx * 32 * 8);
  float *cs = (float *)b.ptr;
  for (int p = 0; p < ctx; p++)
    for (int i = 0; i < 32; i++) {
      float a = (float)p * freq[i];
      cs[(p * 32 + i) * 2] = cosf(a);
      cs[(p * 32 + i) * 2 + 1] = sinf(a);
    }
  return b;
}

static const int kv_sources[] = {2, 8, 14, 20},
                 index_sources[] = {2, 8, 14, 20, 24, 28, 32, 36};

static int is_in(int l, const int *set, int n) {
  for (int i = 0; i < n; i++)
    if (set[i] == l) return 1;
  return 0;
}

static uint64_t request_plan(int rows, int allocate) {
  uint64_t bytes = 0;
#define W(buffer, amount)                                                      \
  do {                                                                         \
    size_t size = (amount);                                                    \
    bytes += gpu_round_up_to_pages(size);                                      \
    if (allocate) buffer = zeros(size);                                        \
  } while (0)
  W(HS, (size_t)rows * HC * DIM * STREAM_BYTES);
  W(MF, (size_t)rows * MIX * 4);
  W(SEL, (size_t)rows * (IDX_TOPK + 1) * 4);
  W(CAND, (size_t)rows * cand_words * 4);
  W(IMG, (size_t)rows);
  for (int e = 0; e < 2; e++) {
    W(EC[e], (size_t)rows * ENGRAM_ROWS * ENGRAM_DIM);
    W(ES[e], (size_t)rows * ENGRAM_ROWS * 8);
  }
#undef W
  return bytes;
}

static void request_capacity(int rows) {
  if (Q.obj) work_capacity(rows);
  // Small forward passes overwrite these rows and do not read the prompt's
  // workspace. Keep room for every verification row (the token and up to the
  // rewind margin's drafts) and every batched row without reallocating
  // between single-token and draft passes.
  int small =
      replay_margin() + 1 > BATCH_ROWS ? replay_margin() + 1 : BATCH_ROWS;
  if (rows <= small) rows = small;
  if (rows <= request_rows && !(rows == small && request_rows > small)) return;
  gpu_mark_to_free(&HS), gpu_mark_to_free(&MF), gpu_mark_to_free(&SEL);
  gpu_mark_to_free(&CAND), gpu_mark_to_free(&IMG);
  for (int e = 0; e < 2; e++)
    gpu_mark_to_free(&EC[e]), gpu_mark_to_free(&ES[e]);
  request_plan(rows, 1);
  request_rows = rows;
}

// The parts every block has: attention, hyper-connections, router and
// shared expert, of the tensors named prefix.*.
static void load_block(Layer *y, const char *prefix) {
  char s[128];
#define LIN(field, name)                                                       \
  snprintf(s, sizeof s, "%s.%s", prefix, name), lin(&y->field, s)
#define VEC(field, name)                                                       \
  vec(&y->field, tensor_index_get(checkpoint, "%s.%s", prefix, name))
  LIN(wq_a, "attn.wq_a"), LIN(wq_b, "attn.wq_b"), LIN(wkv, "attn.wkv");
  LIN(wo_a, "attn.wo_a"), LIN(wo_b, "attn.wo_b"), LIN(gate, "ffn.gate");
  y->wo_a.group = ORANK;
  LIN(sh1, "ffn.shared_experts.w1"), LIN(sh2, "ffn.shared_experts.w2"),
      LIN(sh3, "ffn.shared_experts.w3");
  VEC(attn_norm, "attn_norm.weight"), VEC(ffn_norm, "ffn_norm.weight");
  VEC(q_norm, "attn.q_norm.weight"), VEC(kv_norm, "attn.kv_norm.weight");
  VEC(sink, "attn.attn_sink"), VEC(gate_bias, "ffn.gate.bias");
  if (tensor_index_has(checkpoint, "%s.ffn.gate.bias_vl", prefix))
    VEC(gate_bias_vl, "ffn.gate.bias_vl");
  else
    weight_group_add_alias(weight_group, &y->gate_bias_vl, &y->gate_bias);
  VEC(hc_attn_fn, "hc_attn_fn"), VEC(hc_attn_base, "hc_attn_base"),
      VEC(hc_attn_scale, "hc_attn_scale");
  VEC(hc_ffn_fn, "hc_ffn_fn"), VEC(hc_ffn_base, "hc_ffn_base"),
      VEC(hc_ffn_scale, "hc_ffn_scale");
}

// Window coordinates of a layer's sliding ring or linear prefill staging.
typedef struct {
  // Position of the first row written or read.
  uint32_t pos;
  // Base position subtracted before modulo indexing.
  uint32_t base;
  // Modulus of the ring buffer.
  uint32_t mod;
} Win;

// Per-row attention parameters matching Metal's Att layout.
typedef struct {
  // Sliding window coordinates for this row.
  Win win;
  // Lower position bound of the sliding window.
  uint32_t first;
  // Whether this row attends compressed global KV rows.
  uint32_t comp_rows;
  // Whether compressed rows are stored packed rather than BF16.
  uint32_t packed;
  // Byte offset of this layer's compressed-row slice in a page.
  uint64_t slice_off;
  // Log2 of compressed rows per page, or 0 for flat addressing.
  uint32_t page_shift;
  // Alignment padding.
  uint32_t pad;
} Att;

// One tile of up to 4 (row, slot) pairs sharing a routed expert.
typedef struct {
  // GPU addresses of the expert's three matrices.
  uint64_t p[3];
  // Active pairs in this group (1 to 4).
  uint32_t count;
  // Alignment padding.
  uint32_t pad;
  // Token row indices of each pair.
  uint16_t row[4];
  // Ascending expert-ID slot indices of each pair.
  uint16_t slot[4];
  // Routing weights of each pair.
  float weight[4];
} ExpertGroup;

static_assert(sizeof(ExpertGroup) == 64, "Metal ExpertGroup layout");

// Cached resident GPU addresses for one expert of a layer.
typedef struct {
  // GPU addresses of the expert's three matrices.
  uint64_t p[3];
  // Alignment padding.
  uint64_t pad;
} LayerExpertAddr;

static_assert(sizeof(LayerExpertAddr) == 32, "Metal LayerExpertAddr layout");

// Parameters for GPU-side resident expert group packing.
typedef struct {
  // Batch rows, experts per row, total layer experts, and grid widths.
  uint32_t m, topk, num_experts, up_x, down_x;
  // Whether to copy RT into FAST_RT for host stats after sync.
  uint32_t copy_rt;
  // Number of ExpertGroups processed per threadgroup (1 for both GGUF and
  // MXFP4).
  uint32_t grp_div;
} ResolveParams;

// Target ring and window coordinates for one row of kv_window_batch.
typedef struct {
  // GPU address of the target window ring buffer.
  uint64_t ring;
  // Window coordinates for this row.
  Win win;
  // Alignment padding.
  uint32_t pad;
} KvWinTarget;

static_assert(sizeof(KvWinTarget) == 24, "Metal KvWinTarget layout");

// Per-row buffers and window parameters for batched decode/verify attention.
typedef struct {
  // GPU addresses of query, window ring, compressed KV, index selections, RoPE,
  // and attention output.
  uint64_t q, ring, comp, sel, cs, o;
  // Window and compressed-row addressing metadata.
  Att at;
} AttTarget;

static_assert(sizeof(AttTarget) == 88, "Metal AttTarget layout");

// Bytes reserved in ETAB per layer or draft stage (fits both FEW single-row
// ExpertRef slots and FEW * TOPK ExpertGroup tiles).
static constexpr size_t ETAB_STRIDE = (size_t)FEW * TOPK * sizeof(ExpertGroup);
static_assert(ETAB_STRIDE >= (size_t)FEW * 256,
              "ETAB_STRIDE holds FEW single-row ExpertRef tables");

static uint64_t fixed_plan(int allocate) {
  uint64_t bytes = 2 * gpu_round_up_to_pages((size_t)opt.ctx * 32 * 8);
  if (allocate) {
    cs_base = rope_table(opt.ctx, 10000, 0);
    cs_comp = rope_table(opt.ctx, 160000, 1);
  }
#define W(buffer, amount)                                                      \
  do {                                                                         \
    size_t size = (amount);                                                    \
    bytes += gpu_round_up_to_pages(size);                                      \
    if (allocate) buffer = zeros(size);                                        \
  } while (0)
  W(ETAB, (size_t)(2 * LAYERS + DRAFTS) * ETAB_STRIDE);
  W(logits, (size_t)FEW * VOCAB * 4);
  W(PARTS, FEW * DIM * 8 * 4);
  W(XP, FEW * DIM * 4);
  W(PT, PREDICT * 4);
  W(PC, FEW * PREDICT * 4);
  W(GPR, FEW * EXPERTS * 4);
  W(ASC, (size_t)FEW * HEADS * ATT_ROWS * 4);
  W(AMAX, (size_t)FEW * ATT_CHUNKS * HEADS * 4);
  W(APART, (size_t)FEW * ATT_CHUNKS * HEADS * 514 * 4);
  W(ATGT, (size_t)(LAYERS + DRAFTS) * FEW * sizeof(AttTarget));
  W(KWTGT, (size_t)LAYERS * FEW * sizeof(KvWinTarget));
  W(FAST_RT, (size_t)LAYERS * FEW * 16 * sizeof(int));
  W(INDIRECT, (size_t)(LAYERS + DRAFTS) * 6 * sizeof(uint32_t));
  W(LAYER_ADDRS, (size_t)CACHE_LAYERS * EXPERTS * sizeof(LayerExpertAddr));
  if (opt.draft) {
    W(MAINH, WINDOW * 3 * DIM * 4);
    W(MXA, WINDOW * DIM * 4);
    W(MXN, WINDOW * DIM * 4);
    W(MXQ, WINDOW * DIM * 4);
    W(DHS, BLOCK * HC * DIM * STREAM_BYTES);
    W(DMF, BLOCK * MIX * 4);
    W(BLK, BLOCK * HEAD_DIM * 2);
    W(DSEL, (IDX_TOPK + 1) * 4);
    W(DLOG, (size_t)BLOCK * VOCAB * 4);
    W(DTOK, (BLOCK + 1) * 4);
    W(DEROW, BLOCK * DIM * 2);
    if (allocate) {
      int *sel =
          (int *)DSEL.ptr;  // every drafted row sees every drafted row's key
      sel[0] = BLOCK;
      for (int r = 0; r < BLOCK; r++) sel[1 + r] = r;
      int64_t noise[BLOCK - 1];
      for (int r = 0; r < BLOCK - 1; r++) noise[r] = NOISE;
      io_read_rows(embed_t.fd, embed_t.off, DIM * 2, noise, BLOCK - 1,
                   DEROW.ptr + DIM * 2);
    }
  }
#undef W
  return bytes;
}

static Buf kv_zeros(size_t bytes) {
  Buf buffer = state_alloc(bytes);
  memset(buffer.ptr, 0, bytes);
  return buffer;
}

static void prepare_weights(const char *dir, const Options *options) {
  if (options->deepseek.ced && options->dump_fd >= 0)
    die("per-layer dumps require --ced off");
  opt = *options;
  if (opt.lookup < 0 || opt.lookup > VERIFY_DRAFTS)
    die("--lookup takes off or 1 to %d drafts", VERIFY_DRAFTS);
  if (opt.deepseek.ced &&
      (opt.deepseek.ced < WINDOW || opt.deepseek.ced > 1 << 20))
    die("--ced takes off or 128 to 1048576 replay tokens");
  engram_init(&ngram, dir);
#define K(name) K_##name = gpu_find_kernel(gpu, #name)
  K(mm_fp8), K(mm_bf16), K(mv_fp8), K(mv_bf16), K(mvm_fp8), K(mvm_fp8_8),
      K(mvm_bf16), K(mv_fp8_3), K(mv_bf16_3), K(mvm_fp8_3), K(mvm_fp8_8_3);
  K(mvm_bf16_3), K(mv_fp8_hc_post), K(mvm_fp8_hc_post), K(moe_up), K(moe_down),
      K(moe_up_g), K(moe_down_g), K(moe_up_m), K(moe_up_m_q), K(moe_down_m),
      K(gg_gather), K(act_quant_h);
  K(gather_mxfp4), K(act_quant_mxfp4);
  K(moe_combine), K(moe_parts), K(moe_parts_m), K(resolve_experts_row),
      K(resolve_expert_groups), K(act_quant), K(embed), K(rmsnorm), K(hc_mix),
      K(hc_pre_norm), K(hc_post);
  K(swiglu), K(kv_window), K(kv_window_batch), K(compress), K(index_key),
      K(index_score), K(index_topk), K(attn_out), K(attn_out_batch);
  K(attend_scores), K(attend_values), K(attend_combine), K(attend_scores_batch),
      K(attend_values_batch), K(attend_combine_batch);
  K(route), K(engram_rows), K(engram_gate), K(copy_rows), K(copy_keys),
      K(attend_m), K(hc_mean), K(markov), K(argmax);
  K(cand_topk), K(x_bf16), K(q_rope);
  K(vit_bias), K(vit_norm), K(vit_rope), K(vit_heads), K(vit_attn),
      K(vit_swiglu), K(vit_add), K(vit_unfold);
  checkpoint = tensor_index_open(dir);
  core_weights =
      weight_group_new(gpu, work_slot->account, "DeepSeek dense backbone");
  weight_group = core_weights;
  // the store reads the spans when it starts (expert_store_minimum_bytes),
  // after they are set below
  experts_store = deepseek_expert_store_new(gpu);
  expert_store_set_backbone(experts_store, weight_group_slot(core_weights));
  static const uint8_t ratios[LAYERS] = {
      0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  for (int l = 0; l < LAYERS; l++) {
    Layer *y = &L[l];
    char s[128], prefix[32];
    snprintf(prefix, sizeof prefix, "layers.%d", l);
    load_block(y, prefix);
    y->ratio = ratios[l];
    y->kv_source = is_in(l, kv_sources, 4);
    y->index_source = is_in(l, index_sources, 8);
    y->src = l;
    if (y->ratio)
      for (int i = 0; i < 4; i++)
        if (kv_sources[i] <= l) y->src = kv_sources[i];
    if (y->kv_source) {
      LIN(c_wkv, "attn.compressor.wkv");
      if (y->ratio == 2) LIN(c_wgate, "attn.compressor.wgate");
      VEC(c_norm, "attn.compressor.norm.weight");
      LIN(i_wk, "attn.indexer.wk");
      VEC(i_knorm, "attn.indexer.k_norm.weight");
    }
    if (y->index_source)
      LIN(i_wq_b, "attn.indexer.wq_b"),
          LIN(i_wproj, "attn.indexer.weights_proj");
    if (l == 1 || l == 14) {
      LIN(e_wkv, "engram.wkv");
      weight_group_add_product(
          core_weights, &y->e_qk,
          tensor_index_get(checkpoint, "%s.engram.q_weight", prefix),
          tensor_index_get(checkpoint, "%s.engram.k_weight", prefix));
      y->e_codes =
          tensor_index_get(checkpoint, "layers.%d.engram.embed.weight", l);
      y->e_scales =
          tensor_index_get(checkpoint, "layers.%d.engram.embed.scale", l);
    }
    if (!opt.quiet) fprintf(stderr, "\rloading layer %d/%d", l + 1, LAYERS);
  }
  lin(&head, "head");
  vec(&final_norm, tensor_index_get(checkpoint, "norm.weight"));
  embed_t = tensor_index_get(checkpoint, "embed.weight");
  if (opt.draft) {
    for (int d = 0; d < DRAFTS; d++) {
      char prefix[32];
      snprintf(prefix, sizeof prefix, "mtp.%d", d);
      load_block(&D[d], prefix);
    }
    lin(&main_proj, "mtp.0.main_proj");
    vec(&main_norm, tensor_index_get(checkpoint, "mtp.0.main_norm.weight"));
    vec(&draft_norm, tensor_index_get(checkpoint, "mtp.2.norm.weight"));
    load(&markov_embed,
         tensor_index_get(checkpoint, "mtp.2.markov_head.embed.weight"));
    load(&markov_head,
         tensor_index_get(checkpoint, "mtp.2.markov_head.head.weight"));
  }
  const char *markers[] = {"image_start", "image_end", "image_newline"};
  for (int i = 0; i < 3; i++)
    if (tensor_index_has(checkpoint, "%s", markers[i]))
      load(&image_markers[i], tensor_index_get(checkpoint, "%s", markers[i]));
  if (opt.deepseek.experts) gguf_experts(opt.deepseek.experts);
  deepseek_mxfp4_spans(checkpoint);
  cand_words = (opt.ctx / 8 + 31) / 32 + 1;
  expert_store_set_pass_rows(experts_store, 1);
  expert_store_minimum_bytes(experts_store, opt.draft ? CACHE_LAYERS : LAYERS);
}

int deepseek_load(Gpu *model_gpu, MemorySlot *work, const char *dir,
                  const Options *options) {
  double began = now();
  if (!checkpoint) {
    gpu = model_gpu, work_slot = work;
    memory_slot_init(&state_slot, work->account, MEMORY_STATE, NULL,
                     "DeepSeek state", NULL, NULL);
    event = gpu_event_new(gpu);
    pass_before_yield = before_yield;
    prepare_weights(dir, options);
  }
  MemorySlot *core = weight_group_slot(core_weights);
  memory_pin(core, 1);
  expert_store_set_request_running(experts_store, 1);
  int small =
      replay_margin() + 1 > BATCH_ROWS ? replay_margin() + 1 : BATCH_ROWS;
  expert_store_set_pass_rows(experts_store, 1);
  uint64_t workspace =
      model_buffers_ready
          ? work->payload - resizable_bytes() + work_bytes(small) +
                request_plan(small, 0)
          : fixed_plan(0) + work_bytes(small) + request_plan(small, 0);
  uint64_t minimum = weight_group_required_bytes(core_weights) + workspace +
                     expert_store_minimum_bytes(
                         experts_store, opt.draft ? CACHE_LAYERS : LAYERS);
  if (!memory_wait_for_minimum(core->account, minimum)) {
    memory_pin(core, 0);
    return 0;
  }
  // The clock keeper's buffer fits in the minimum, so a load that finds no
  // room fails above instead of ending the program.
  if (!clock_keeper) clock_keeper = gpu_clock_keeper_new(gpu, work);
  if (model_buffers_ready) request_capacity(1);
  if (!weight_group_load(core_weights)) {
    memory_pin(core, 0);
    return 0;
  }
  for (int l = 0; l < LAYERS; l++) {
    Layer *y = &L[l];
    if (!opt.deepseek.experts) {
      float maximum = 0;
      for (int d = 0; d < DIM; d++)
        maximum = fmaxf(maximum, fabsf(((const float *)y->ffn_norm.ptr)[d]));
      // RMSNorm bounds a channel by sqrt(DIM)*max|weight|. The factor
      // 1.125 covers BF16 and E4M3 rounding before scaled-half staging.
      if (!(maximum * sqrtf(DIM) * 1.125f < 511.75f))
        die("layer %d FFN norm exceeds the MXFP4 activation-staging range", l);
    }
  }
  if (!model_buffers_ready) {
    for (int l = 0; l < LAYERS; l++) {
      Layer *y = &L[l];
      y->ring = kv_zeros(RING * HEAD_DIM * 2);
      if (y->kv_source) y->cstate = kv_zeros(2 * PENDING * HEAD_DIM * 4);
    }
    for (int d = 0; opt.draft && d < DRAFTS; d++)
      D[d].ring = kv_zeros(RING * HEAD_DIM * 2);
    request_capacity(1);
    work_capacity(small);
    fixed_plan(1);
    expert_store_start(experts_store, 0, opt.draft ? CACHE_LAYERS : LAYERS);
    base_state();
    model_buffers_ready = 1;
  }
  dense_bytes = weight_group_resident_bytes(core_weights);
  note_required_bytes();
  fprintf(stderr, "loaded %.1f GiB of dense weights in %.1f s\n",
          dense_bytes / GiB, now() - began);
  return 1;
}

// ---- dispatch helpers ----

typedef struct {
  uint32_t n, k, group_rows, group_k, round, split;
} MV;

typedef struct {
  MV mv;
  uint32_t m, lda, ldy;
} MVM;

typedef struct {
  uint32_t m, n, k, round, lda, ldy;
} MM;

static MV mv_params(const Lin *w, int round) {
  // split K over up to 8 simdgroups until there are about 1024 threadgroups
  uint32_t split = 1;
  while (split < 8 && (uint64_t)w->n * split / 32 < 1024 &&
         w->k / 16 / (split * 2) >= 64)
    split *= 2;
  return (MV){w->n,
              w->k,
              w->group ? w->group : w->n,
              w->group ? w->k : 0,
              (uint32_t)round,
              split};
}

// A matrix of products() and where its outputs go (rows at stride ldy).
typedef struct {
  const Lin *w;
  const Buf *out;
  size_t off;
  uint32_t ldy;
} Prod;

static void linear(GpuCommandBuffer *c, const Lin *w, int m, const Buf *in,
                   size_t in_off, uint32_t lda, const Buf *out, size_t out_off,
                   uint32_t ldy, int round);

// linear() with up to 3 matrices of one kind (FP8 or BF16), k and split on
// the same rows; with up to FEW rows (one when decoding; a verify pass's rows
// share each weight load, as decoding computes them), in one dispatch.
static void products(GpuCommandBuffer *c, int count, const Prod *p, int m,
                     const Buf *in, size_t in_off, uint32_t lda, int round) {
  if (!small_rows(m)) {
    // When multiple ungrouped FP8 products share one input, convert x to BF16
    // once in XB and reuse it across all products.
    int shared_fp8 = count > 1 && p[0].w->s.obj != 0 && !p[0].w->group;
    for (int j = 1; shared_fp8 && j < count; j++)
      shared_fp8 &=
          p[j].w->s.obj != 0 && !p[j].w->group && p[j].w->k == p[0].w->k;
    if (shared_fp8) {
      int k = p[0].w->k;
      uint32_t m_pad = ((uint32_t)m + 127u) / 128u * 128u;
      if ((size_t)m_pad * (size_t)k * 2 > XB.size)
        die("products: %d rows of %d", m, k);
      uint32_t klm[3] = {(uint32_t)k, lda, m_pad};
      gpu_select_kernel(c, K_x_bf16);
      gpu_bind_buffer(c, 0, in, in_off);
      gpu_bind_buffer(c, 1, &XB, 0);
      gpu_copy_bytes(c, 2, klm, sizeof klm);
      gpu_run_kernel(c, (uint32_t)(k / 256), (uint32_t)m, 1, 64, 1, 1);
      uint32_t tiles_m = ((uint32_t)m + 127u) / 128u;
      gpu_parallel_begin(c);
      for (int j = 0; j < count; j++) {
        const Lin *w = p[j].w;
        MM mp = {(uint32_t)m,     (uint32_t)w->n, (uint32_t)w->k,
                 (uint32_t)round, (uint32_t)w->k, p[j].ldy};
        gpu_select_kernel(c, K_mm_fp8);
        gpu_bind_buffer(c, 0, &w->w, 0);
        gpu_bind_buffer(c, 1, &w->s, 0);
        gpu_bind_buffer(c, 2, &XB, 0);
        gpu_bind_buffer(c, 3, p[j].out, p[j].off);
        gpu_copy_bytes(c, 4, &mp, sizeof mp);
        uint32_t tiles_n = ((uint32_t)w->n + 63u) / 64u;
        gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, 128, 1, 1);
      }
      gpu_parallel_end(c);
      return;
    }
    int all_bf16 = count > 1;
    for (int j = 0; all_bf16 && j < count; j++) all_bf16 &= p[j].w->s.obj == 0;
    if (all_bf16) gpu_parallel_begin(c);
    for (int j = 0; j < count; j++)
      linear(c, p[j].w, m, in, in_off, lda, p[j].out, p[j].off, p[j].ldy,
             round);
    if (all_bf16) gpu_parallel_end(c);
    return;
  }
  // Keep the scalar-equivalent kernels' register bound (KERNEL_ROWS). Each
  // segment retains the same per-row product and accumulation order.
  if (m > KERNEL_ROWS) {
    gpu_parallel_begin(c);
    for (int first = 0; first < m; first += KERNEL_ROWS) {
      int rows = m - first < KERNEL_ROWS ? m - first : KERNEL_ROWS;
      Prod part[3];
      for (int j = 0; j < count; j++) {
        part[j] = p[j];
        part[j].off += (size_t)first * p[j].ldy * sizeof(float);
      }
      products(c, count, part, rows, in,
               in_off + (size_t)first * lda * sizeof(float), lda, round);
    }
    gpu_parallel_end(c);
    return;
  }
  MVM q = {mv_params(p[0].w, round), (uint32_t)m, lda, p[0].ldy};
  uint32_t rows[3][2],
      width = 0;  // each product's rows and output stride, and the grid's width
  int fp8 = p[0].w->s.obj != 0, one = count == 1;
  int fp8_wide = fp8 && m > 4;
  gpu_select_kernel(c, m == 1     ? fp8   ? one ? K_mv_fp8 : K_mv_fp8_3
                                    : one ? K_mv_bf16
                                          : K_mv_bf16_3
                       : fp8_wide ? one ? K_mvm_fp8_8 : K_mvm_fp8_8_3
                       : fp8      ? one ? K_mvm_fp8 : K_mvm_fp8_3
                       : one      ? K_mvm_bf16
                                  : K_mvm_bf16_3);
  uint32_t rows_per_tg = fp8_wide ? 16u : 32u;
  for (int j = 0; j < count; j++) {  // weights, scales, outputs: buffers 0, 1,
                                     // 3, then 5 to 7 and 8 to 10
    if (mv_params(p[j].w, round).split != q.mv.split)
      die("products of different splits");
    rows[j][0] = p[j].w->n, rows[j][1] = p[j].ldy;
    uint32_t tgs = (p[j].w->n * q.mv.split + rows_per_tg - 1u) / rows_per_tg;
    width = tgs > width ? tgs : width;
    gpu_bind_buffer(c, j ? 3 * j + 2 : 0, &p[j].w->w, 0);
    if (fp8) gpu_bind_buffer(c, j ? 3 * j + 3 : 1, &p[j].w->s, 0);
    gpu_bind_buffer(c, j ? 3 * j + 4 : 3, p[j].out, p[j].off);
  }
  gpu_bind_buffer(c, 2, in, in_off),
      gpu_copy_bytes(c, 4, &q, m == 1 ? sizeof q.mv : sizeof q);
  if (!one) gpu_copy_bytes(c, 11, rows, count * sizeof rows[0]);
  gpu_run_kernel(c, width, count, 1, 256, 1, 1);
}

// y = x W^T for m rows of x (row stride lda) into rows of y (stride ldy); a
// grouped W (wo_a) multiplies each input slice with its rows.
static void linear(GpuCommandBuffer *c, const Lin *w, int m, const Buf *in,
                   size_t in_off, uint32_t lda, const Buf *out, size_t out_off,
                   uint32_t ldy, int round) {
  if (small_rows(m)) {
    products(c, 1, &(Prod){w, out, out_off, ldy}, m, in, in_off, lda, round);
    return;
  }
  int groups = w->group ? w->n / w->group : 1, n = w->n / groups,
      fp8 = w->s.obj != 0;
  uint32_t m_pad = ((uint32_t)m + 127u) / 128u * 128u;
  size_t grp_xb = (size_t)m_pad * (size_t)w->k * 2;
  if (fp8 && grp_xb > XB.size) die("linear: %d rows of %d", m, w->k);
  if (fp8) {
    int max_g = (int)(XB.size / grp_xb);
    if (max_g < 1) max_g = 1;
    if (max_g > groups) max_g = groups;
    uint32_t tiles_n = ((uint32_t)n + 63u) / 64u;
    uint32_t tiles_m = ((uint32_t)m + 127u) / 128u;
    for (int g = 0; g < groups; g += max_g) {
      int gb = groups - g < max_g ? groups - g : max_g;
      MM p = {(uint32_t)m,     (uint32_t)n,    (uint32_t)w->k,
              (uint32_t)round, (uint32_t)w->k, ldy};
      size_t row0 = (size_t)g * n, x = in_off + (size_t)g * (size_t)w->k * 4;
      uint32_t klm[3] = {(uint32_t)w->k, lda, m_pad};
      gpu_select_kernel(c, K_x_bf16);
      gpu_bind_buffer(c, 0, in, x);
      gpu_bind_buffer(c, 1, &XB, 0);
      gpu_copy_bytes(c, 2, klm, sizeof klm);
      gpu_run_kernel(c, (uint32_t)(w->k / 256), (uint32_t)m, (uint32_t)gb, 64,
                     1, 1);
      gpu_select_kernel(c, K_mm_fp8);
      gpu_bind_buffer(c, 0, &w->w, row0 * (size_t)w->k);
      gpu_bind_buffer(c, 1, &w->s, row0 / 32 * (size_t)(w->k / 32));
      gpu_bind_buffer(c, 2, &XB, 0);
      gpu_bind_buffer(c, 3, out, out_off + row0 * 4);
      gpu_copy_bytes(c, 4, &p, sizeof p);
      gpu_run_kernel(c, tiles_n * tiles_m, (uint32_t)gb, 1, 128, 1, 1);
    }
    return;
  }
  for (int g = 0; g < groups; g++) {
    MM p = {(uint32_t)m,     (uint32_t)n, (uint32_t)w->k,
            (uint32_t)round, lda,         ldy};
    size_t row0 = (size_t)g * n, x = in_off + (size_t)g * (size_t)w->k * 4;
    gpu_select_kernel(c, K_mm_bf16);
    gpu_bind_buffer(c, 0, &w->w, row0 * (size_t)w->k * 2);
    gpu_bind_buffer(c, 2, in, x);
    gpu_bind_buffer(c, 3, out, out_off + row0 * 4);
    gpu_copy_bytes(c, 4, &p, sizeof p);
    uint32_t tiles_n = ((uint32_t)n + 63u) / 64u;
    uint32_t tiles_m = ((uint32_t)m + 63u) / 64u;
    gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, 128, 1, 1);
  }
}

// The logits of m rows of X (up to FEW) into y, rows of VOCAB.
static void head_out(GpuCommandBuffer *c, int m, const Buf *y) {
  if (!head_q6.obj) {
    linear(c, &head, m, &X, 0, DIM, y, 0, VOCAB, 0);
    return;
  }
  if (m > KERNEL_ROWS) gpu_parallel_begin(c);
  for (int first = 0; first < m; first += KERNEL_ROWS) {
    uint32_t n = m - first < KERNEL_ROWS ? m - first : KERNEL_ROWS;
    gpu_select_kernel(c, n == 1   ? K_gg_head1
                         : n <= 4 ? K_gg_head4
                                  : K_gg_head8);
    gpu_bind_buffer(c, 0, &head_q6, 0),
        gpu_bind_buffer(c, 1, &X, (size_t)first * DIM * 4);
    gpu_bind_buffer(c, 2, y, (size_t)first * VOCAB * 4),
        gpu_copy_bytes(c, 3, &n, 4);
    gpu_run_kernel(c, VOCAB / 32, 1, 1, 256, 1, 1);
  }
  if (m > KERNEL_ROWS) gpu_parallel_end(c);
}

static void quant(GpuCommandBuffer *c, const Buf *in, const Buf *out,
                  size_t n) {
  gpu_select_kernel(c, K_act_quant);
  gpu_bind_buffer(c, 0, in, 0);
  gpu_bind_buffer(c, 1, out, 0);
  gpu_run_kernel(c, n / 256, 1, 1, 256, 1, 1);
}

// Rows [first, first + count) of 512 values between buffers whose row of
// position p is (p - base) % mod: kernel K_copy_rows for FP32 rows,
// K_copy_keys for BF16 (key) rows.
typedef struct {
  uint32_t first, count, src_base, src_mod, dst_base, dst_mod;
} Copy;

static void copy_rows(GpuCommandBuffer *c, const Buf *src, size_t src_off,
                      const Buf *dst, size_t dst_off, Copy copy, int k) {
  if (!copy.count) return;
  gpu_select_kernel(c, k);
  gpu_bind_buffer(c, 0, src, src_off), gpu_bind_buffer(c, 1, dst, dst_off),
      gpu_copy_bytes(c, 2, &copy, sizeof copy);
  gpu_run_kernel(c, 2, copy.count, 1, 256, 1, 1);
}

// Block y's hyper-connection mixes (of its attention, or its FFN) of streams
// h into mix, and in the dispatch of their second part, the block's input
// from h with the mix pre (see the forward pass) into X and XQ (hc_pre_norm);
// with xp, the attention's mixes also give the residual part of the FFN
// input into xp (see the residual function).
static void hc_mix(GpuCommandBuffer *c, int m, const Buf *h, size_t h_off,
                   const Layer *y, int ffn, const Buf *mix, size_t mix_off,
                   const Buf *pre, size_t pre_off, const Buf *xp) {
  uint32_t res = xp != 0;
  gpu_select_kernel(c, K_hc_mix);
  gpu_bind_buffer(c, 0, ffn ? &y->hc_ffn_fn : &y->hc_attn_fn, 0),
      gpu_bind_buffer(c, 1, h, h_off), gpu_bind_buffer(c, 2, &PART, 0);
  gpu_run_kernel(c, 16, m, 1, 256, 1, 1);
  gpu_select_kernel(c, K_hc_pre_norm);
  gpu_bind_buffer(c, 0, h, h_off), gpu_bind_buffer(c, 1, pre, pre_off),
      gpu_bind_buffer(c, 2, ffn ? &y->ffn_norm : &y->attn_norm, 0);
  gpu_bind_buffer(c, 3, &X, 0), gpu_bind_buffer(c, 4, &XQ, 0),
      gpu_bind_buffer(c, 5, &PART, 0),
      gpu_bind_buffer(c, 6, ffn ? &y->hc_ffn_scale : &y->hc_attn_scale, 0);
  gpu_bind_buffer(c, 7, ffn ? &y->hc_ffn_base : &y->hc_attn_base, 0),
      gpu_bind_buffer(c, 8, mix, mix_off), gpu_copy_bytes(c, 11, &res, 4);
  if (xp) gpu_bind_buffer(c, 9, &y->ffn_norm, 0), gpu_bind_buffer(c, 10, xp, 0);
  gpu_run_kernel(c, m, 2, 1, 1024, 1, 1);
}

static void hc_pre_norm(GpuCommandBuffer *c, int m, const Buf *h, size_t h_off,
                        const Buf *mix, size_t mix_off, const Buf *w) {
  gpu_select_kernel(c, K_hc_pre_norm);
  gpu_bind_buffer(c, 0, h, h_off), gpu_bind_buffer(c, 1, mix, mix_off),
      gpu_bind_buffer(c, 2, w, 0), gpu_bind_buffer(c, 3, &X, 0),
      gpu_bind_buffer(c, 4, &XQ, 0);
  gpu_run_kernel(c, m, 1, 1, 1024, 1, 1);
}

// ---- Engram ----

double phase_s[7];  // decoding: rows read, routing waits, expert loads,
                    // prefetch, encoding, adapt, drafting
static int32_t
    *history;  // the state in use's compressed ids of the previous three tokens

// An image position (a negative token) takes part in no n-gram
// (NgramHashState's DEAD): its own n-gram is all pad, which engram() leaves
// unused, and the positions after it look back no further.
static void engram_hash(int token, int pos, int64_t rows[2][ENGRAM_ROWS]) {
  int64_t t[4];
  int dead = token < 0;
  t[0] = dead ? ngram.pad : ngram.map[token];
  for (int s = 1, stop = dead; s < 4; s++) {
    stop |= pos < s || history[s - 1] < 0;
    t[s] = stop ? ngram.pad : history[s - 1];
  }
  for (int e = 0; e < 2; e++) {
    int64_t roll = t[0] * ngram.multipliers[e * 4];
    for (int i = 1; i < 4; i++) {
      roll ^= t[i] * ngram.multipliers[e * 4 + i];
      for (int h = 0; h < 8; h++)
        rows[e][(i - 1) * 8 + h] =
            roll % ngram.primes[(e * 3 + i - 1) * 8 + h] +
            ngram.offsets[e * 24 + (i - 1) * 8 + h];
    }
  }
  history[2] = history[1], history[1] = history[0],
  history[0] = dead ? -1 : (int32_t)t[0];
}

// Arguments for reading Engram scale rows in parallel with code rows.
typedef struct {
  // File descriptor of the scale tensor.
  int fd;
  // Byte offset of the scale tensor in the file.
  uint64_t off;
  // Row indices to read.
  const int64_t *rows;
  // Total row count to read.
  int count;
  // Destination buffer for the scale rows.
  uint8_t *dst;
} EngramScaleTask;

// Worker body reading Engram scale rows concurrently with Engram code rows.
static void read_engram_scales_task(void *ctx) {
  EngramScaleTask *t = ctx;
  io_read_rows(t->fd, t->off, 8, t->rows, t->count, t->dst);
}

// Reads the m tokens' table rows of Engram layer e into EC[e] and ES[e].
static void engram_read(int e, const int64_t (*rows)[2][ENGRAM_ROWS], int m,
                        uint8_t *codes, uint8_t *scales) {
  Layer *y = &L[e ? 14 : 1];
  int count = m * ENGRAM_ROWS;
  int64_t stack_r[FEW * ENGRAM_ROWS];
  int64_t *r = m <= FEW ? stack_r : xmalloc((size_t)count * sizeof *r);
  for (int i = 0; i < m; i++)
    memcpy(r + i * ENGRAM_ROWS, rows[i][e], ENGRAM_ROWS * sizeof *r);
  EngramScaleTask task = {y->e_scales.fd, y->e_scales.off, r, count, scales};
  ThreadsGroup *g = threads_group_new();
  threads_async(g, m <= FEW ? THREADS_INTERACTIVE : THREADS_INITIATED, &task,
                read_engram_scales_task);
  io_read_rows(y->e_codes.fd, y->e_codes.off, ENGRAM_DIM, r, count, codes);
  threads_group_wait(g);
  threads_group_free(g);
  if (m > FEW) free(r);
}

// ---- one layer for a batch of rows ----

typedef struct {
  // Rows, and the position of the first.
  int m, pos;
  // Its first row in the request buffers HS, MF and SEL.
  int row;
} Batch;

static size_t hs_off(const Batch *b) {
  return (size_t)b->row * HC * DIM * STREAM_BYTES;
}

static size_t mf_off(const Batch *b) { return (size_t)b->row * MIX * 4; }

static void engram(GpuCommandBuffer *c, const Batch *b, int l) {
  int e = l == 14, m = b->m;
  gpu_select_kernel(c, K_engram_rows);
  gpu_bind_buffer(c, 0, &EC[e], (size_t)b->row * ENGRAM_ROWS * ENGRAM_DIM),
      gpu_bind_buffer(c, 1, &ES[e], (size_t)b->row * ENGRAM_ROWS * 8);
  gpu_bind_buffer(c, 2, &EX, 0);
  gpu_run_kernel(c, m * ENGRAM_ROWS * ENGRAM_DIM / 256, 1, 1, 256, 1, 1);
  linear(c, &L[l].e_wkv, m, &EX, 0, ENGRAM_ROWS * ENGRAM_DIM, &EKV, 0,
         (HC + 1) * DIM, 1);
  gpu_select_kernel(
      c,
      K_engram_gate);  // rows of image spans pass through (their gate is shut)
  gpu_bind_buffer(c, 0, &HS, hs_off(b)), gpu_bind_buffer(c, 1, &EKV, 0),
      gpu_bind_buffer(c, 2, &L[l].e_qk, 0), gpu_bind_buffer(c, 3, &IMG, b->row);
  gpu_run_kernel(c, HC, m, 1, 1024, 1, 1);
}

// packed: whether the compressor writes the rows, and index_key the keys,
// packed, not BF16. slice_off and page_shift select paged addressing when
// page_shift > 0.
typedef struct {
  uint32_t ratio, start, row0, packed;
  uint64_t slice_off;
  uint32_t page_shift, pad;
} Groups;

// cand: words of a row's candidate bits, 0: none; packed: whether the index
// keys are packed, not BF16; page_shift and slice_off select paged addressing.
typedef struct {
  uint32_t pos, ratio, stride, cand, packed, page_shift;
  uint64_t slice_off;
} Index;

// inference/config.json: candidate_source_layer, candidate_topk_blocks (of
// candidate_block_size 8 positions). Up to CAND_TOP blocks, all are candidates.
static constexpr int CAND_LAYER = 20, CAND_TOP = 2048;

// Per-layer flag set during step_rows when all 384 experts of the layer are
// resident and committed in LAYER_ADDRS (skips residual/lookahead predictions).
static uint8_t step_layer_fast[LAYERS];

// Of the experts predicted for each of the next two layers, the top 3 are
// read ahead unless resident, while fewer than INFLIGHT prefetches are
// reading. The prediction one layer ahead, made a layer after the one two
// ahead, first cancels that layer's read-aheads not yet started outside its
// top KEEP.
static constexpr int AHEAD = 3, KEEP = 6, INFLIGHT = 6;
static_assert(AHEAD >= 1 && AHEAD <= KEEP,
              "bounded native prefetch candidates");
// A decoded row's near misses: the experts with its highest router logits
// among those not selected (expert_store_credit_near_misses).
static constexpr int NEAR_MISSES = 10;

// A routing of a batch's rows: their logits (rows of y's gate.n), the layer
// whose bias selects, where row 0's indices go (the rows' at stride), and the
// top k, weighted or not.
typedef struct {
  const Buf *lg;
  size_t lg_off;
  const Layer *y;
  const Buf *out;
  size_t off;
  uint32_t k, stride, weighted;
} Routing;

static void route_top(GpuCommandBuffer *c, int m, const Routing *r, int count,
                      int row);

// Whether m rows read ahead as a decoded row does (see read_ahead): one row,
// or a verify pass's rows when decoding exactly. With --substitute an expert
// still being read is waited for, not replaced, so there a verify pass's
// rows read ahead only the next layer's (read_ahead_rows): reading ahead as
// many as for single rows doubled its reads ahead and took 8% of the speed.
static int full_ahead(int m) {
  return !prompt_pass &&
         (m == 1 || (small_rows(m) && opt.deepseek.substitute <= 0));
}

// Whether layer l needs residual-based expert prediction before attention.
static int need_residual_pred(int m, int l) {
  return full_ahead(m) && !(opt.routes_fd < 0 && step_layer_fast[l]);
}

// Decoding (m <= FEW rows): layer l's experts predicted from the residual part
// of each row's FFN input (XP, see hc_mix), known before its attention: the
// router's logits into GPR, from which forecast_keep takes each row's top KEEP
// on the CPU. For the routes trace the GPU takes them, into PC (row r's at r
// PREDICT), and for one row also its top PREDICT into PT.
static void predict_residual(GpuCommandBuffer *c, int m, int l) {
  linear(c, &L[l].gate, m, &XP, 0, DIM, &GPR, 0, EXPERTS, 0);
  if (opt.routes_fd < 0) return;
  Routing r[2] = {{&GPR, 0, &L[l], &PC, 0, KEEP, PREDICT, 0},
                  {&GPR, 0, &L[l], &PT, 0, PREDICT, PREDICT, 0}};
  route_top(c, m, r, m == 1 ? 2 : 1, 0);
}

// Each row's top KEEP experts by the residual's logits (GPR), ranked by the
// key the route kernel ranks by (softplus, square root, the layer's bias), into
// PC: the forecasts only steer read-ahead, so the CPU takes them once the
// products are done, instead of a dispatch of the GPU's.
static void forecast_keep(int m, int l) {
  const float *bias = (const float *)L[l].gate_bias.ptr;
  for (int r = 0; r < m; r++) {
    const float *lg = (const float *)GPR.ptr + (size_t)r * EXPERTS;
    float key[EXPERTS];
    for (int t = 0; t < EXPERTS; t++) {
      float x = lg[t], u = expf(x), v = 1 + u;
      key[t] = sqrtf(x > 20 ? x : v == 1 ? u : logf(v) * u / (v - 1)) + bias[t];
    }
    int *pc = (int *)PC.ptr + (size_t)r * PREDICT;
    for (int k = 0; k < KEEP; k++) {
      int best = 0;
      for (int t = 1; t < EXPERTS; t++)
        if (key[t] > key[best]) best = t;
      pc[k] = best, key[best] = -INFINITY;
    }
  }
}

// One row's attention when decoding: chunks of ATT_CHUNK of the up to
// ATT_ROWS rows it sees spread over threadgroups (see attend_scores): the
// scores of 4 heads and the values of 16 heads per pair of chunks, then the
// chunks' sums per head and half of its columns.
static void attend_one(GpuCommandBuffer *c, const Buf *q, size_t q_off,
                       const Buf *ring, const Buf *comp, const Buf *sel,
                       size_t sel_off, const Buf *sink, const Buf *cs,
                       size_t cs_off, const Buf *o, size_t o_off,
                       const Att *at) {
  gpu_select_kernel(c, K_attend_scores);
  gpu_bind_buffer(c, 0, q, q_off), gpu_bind_buffer(c, 1, ring, 0),
      gpu_bind_buffer(c, 2, comp, 0), gpu_bind_buffer(c, 3, sel, sel_off),
      gpu_bind_buffer(c, 4, cs, cs_off);
  gpu_bind_buffer(c, 5, &ASC, 0), gpu_bind_buffer(c, 6, &AMAX, 0),
      gpu_copy_bytes(c, 7, at, sizeof *at);
  gpu_run_kernel(c, HEADS / 4, (ATT_CHUNKS + 1) / 2, 1, 512, 1, 1);
  gpu_select_kernel(c, K_attend_values);
  gpu_bind_buffer(c, 0, ring, 0), gpu_bind_buffer(c, 1, comp, 0),
      gpu_bind_buffer(c, 2, sel, sel_off), gpu_bind_buffer(c, 3, &ASC, 0),
      gpu_bind_buffer(c, 4, &AMAX, 0);
  gpu_bind_buffer(c, 5, &APART, 0), gpu_copy_bytes(c, 6, at, sizeof *at);
  gpu_run_kernel(c, HEADS / 16 * 2, (ATT_CHUNKS + 1) / 2, 1, 512, 1, 1);
  gpu_select_kernel(c, K_attend_combine);
  gpu_bind_buffer(c, 0, &APART, 0), gpu_bind_buffer(c, 1, &AMAX, 0),
      gpu_bind_buffer(c, 2, sink, 0), gpu_bind_buffer(c, 3, o, o_off),
      gpu_bind_buffer(c, 4, sel, sel_off);
  gpu_copy_bytes(c, 5, at, sizeof *at);
  gpu_run_kernel(c, HEADS, 2, 1, 128, 1, 1);
}

// Dispatches batched decode/verify attention over m AttTarget descriptors
// stored at ATGT slot `slot` (0..LAYERS + DRAFTS - 1).
static void attend_batch(GpuCommandBuffer *c, int slot, int m,
                         const Buf *sink) {
  size_t toff = (size_t)slot * FEW * sizeof(AttTarget);
  gpu_select_kernel(c, K_attend_scores_batch);
  gpu_bind_buffer(c, 0, &ATGT, toff);
  gpu_bind_buffer(c, 1, &ASC, 0);
  gpu_bind_buffer(c, 2, &AMAX, 0);
  gpu_run_kernel(c, HEADS / 4, (ATT_CHUNKS + 1) / 2, (uint32_t)m, 512, 1, 1);
  gpu_select_kernel(c, K_attend_values_batch);
  gpu_bind_buffer(c, 0, &ATGT, toff);
  gpu_bind_buffer(c, 1, &ASC, 0);
  gpu_bind_buffer(c, 2, &AMAX, 0);
  gpu_bind_buffer(c, 3, &APART, 0);
  gpu_run_kernel(c, HEADS / 16 * 2, (ATT_CHUNKS + 1) / 2, (uint32_t)m, 512, 1,
                 1);
  gpu_select_kernel(c, K_attend_combine_batch);
  gpu_bind_buffer(c, 0, &ATGT, toff);
  gpu_bind_buffer(c, 1, &APART, 0);
  gpu_bind_buffer(c, 2, &AMAX, 0);
  gpu_bind_buffer(c, 3, sink, 0);
  gpu_run_kernel(c, HEADS, 2, (uint32_t)m, 128, 1, 1);
}

// Rows of several sequences at once (deepseek_decode_rows): row r is the token
// at position row_pos[r] of state row_state[r]. 0 rows: one sequence.
static State *row_state[FEW];
static int row_pos[FEW], nrows;
static const State *bound;  // the state the layers' buffers are bound to
static void bind(const State *s);

// The attention of the batch's rows r0 .. r0 + m - 1, one sequence at
// positions pos ..: their keys into the window, a KV source's compressor,
// an index source's selection, sparse attention and the outputs' inverse
// RoPE. Their index selections go to SEL's rows from srow.
static void attend_rows(GpuCommandBuffer *c, int l, int m, int pos, int r0,
                        int srow) {
  Layer *y = &L[l], *src = &L[y->src];
  // Whether the compressed rows that the rows attend are packed.
  uint32_t packed = y->ratio && opt.deepseek.packed_state_rows;
  const Buf *cs = y->ratio ? &cs_comp : &cs_base;
  uint32_t p32 = pos;
  // The window keys: the ring when decoding; for a prompt batch, rows of WIN
  // from the earliest position any of its rows sees, loaded from the ring.
  const Buf *win = m == 1 ? &y->ring : &WIN;
  const Buf *kv_addrs = bound ? &bound->kv.gpu_addrs : win;
  uint32_t base = m == 1 ? 0 : (pos >= WINDOW - 1 ? pos - (WINDOW - 1) : 0),
           mod = m == 1 ? RING : 1u << 30;
  size_t x = (size_t)r0 * DIM * 4, q = (size_t)r0 * HEADS * HEAD_DIM * 4;
  if (m > 1) gpu_parallel_begin(c);
  if (m > 1)
    copy_rows(c, &y->ring, 0, &WIN, 0,
              (Copy){base, pos - base, 0, RING, base, mod}, K_copy_keys);
  Win wp = {p32, base, mod};
  gpu_select_kernel(c, K_kv_window);
  gpu_bind_buffer(c, 0, &KV, (size_t)r0 * HEAD_DIM * 4),
      gpu_bind_buffer(c, 1, &y->kv_norm, 0), gpu_bind_buffer(c, 2, cs, 0),
      gpu_bind_buffer(c, 3, win, 0);
  gpu_copy_bytes(c, 4, &wp, sizeof wp);
  gpu_run_kernel(c, m, 1, 1, 512, 1, 1);
  if (m > 1) gpu_parallel_end(c);
  int visible =
      y->ratio ? (pos + m) / y->ratio : 0;  // compressed rows the last row sees
  if (y->kv_source) {
    // CK and CS rows 2.. are the batch's positions; rows 0, 1 the two before,
    // kept in cstate between batches.
    size_t row2 = 2 * HEAD_DIM * 4,
           half = PENDING * HEAD_DIM * 4;  // half: cstate's score rows
    uint32_t g0 = pos, groups = m;  // groups completed in this batch
    if (y->ratio == 2) {
      products(c, 2,
               (Prod[]){{&y->c_wkv, &CK, row2, HEAD_DIM},
                        {&y->c_wgate, &CS, row2, HEAD_DIM}},
               m, &X, x, DIM, 0);
      g0 = pos & ~1u, groups = (pos + m - g0) / 2;
      if (groups) {
        Copy in = {pos >= 2 ? pos - 2 : 0,
                   pos >= 2 ? 2 : pos,
                   0,
                   PENDING,
                   pos - 2,
                   1u << 30};
        gpu_parallel_begin(c);
        copy_rows(c, &y->cstate, 0, &CK, 0, in, K_copy_rows);
        copy_rows(c, &y->cstate, half, &CS, 0, in, K_copy_rows);
        gpu_parallel_end(c);
      }
      uint32_t w = m < PENDING ? m : PENDING;
      Copy out = {pos + m - w, w, pos - 2, 1u << 30, 0, PENDING};
      gpu_parallel_begin(c);
      copy_rows(c, &CK, 0, &y->cstate, 0, out, K_copy_rows);
      copy_rows(c, &CS, 0, &y->cstate, half, out, K_copy_rows);
      gpu_parallel_end(c);
    } else {
      linear(c, &y->c_wkv, m, &X, x, DIM, &CK, row2, HEAD_DIM, y->ratio == 1);
    }
    if ((bounded || replaying) && groups) {
      // The copied rows of groups completed before the branch point stay,
      // keeping shared CoW prefix pages untouched during replay.
      uint32_t r = (uint32_t)y->ratio,
               keep = replay_keep / r * r;  // first group ending at or after it
      if (keep > g0) {
        uint32_t skip = (keep - g0) / r;
        groups = skip < groups ? groups - skip : 0, g0 = keep;
      }
    }
    if (groups) {
      Groups gc = {(uint32_t)y->ratio,
                   g0,
                   g0 - pos + 2,
                   opt.deepseek.packed_state_rows != 0,
                   y->comp_off,
                   y->kv_page_shift,
                   0};
      gpu_select_kernel(c, K_compress);
      gpu_bind_buffer(c, 0, &CK, 0), gpu_bind_buffer(c, 1, &CS, 0),
          gpu_bind_buffer(c, 2, &y->c_norm, 0), gpu_bind_buffer(c, 3, cs, 0);
      gpu_bind_buffer(c, 4, &LAT, 0), gpu_bind_buffer(c, 5, kv_addrs, 0),
          gpu_copy_bytes(c, 6, &gc, sizeof gc);
      gpu_run_kernel(c, groups, 1, 1, 512, 1, 1);
      linear(c, &y->i_wk, groups, &LAT, 0, HEAD_DIM, &IK, 0, IDX_DIM, 1);
      Groups gk = gc;
      gk.slice_off = y->key_off;
      gpu_select_kernel(c, K_index_key);
      gpu_bind_buffer(c, 0, &IK, 0), gpu_bind_buffer(c, 1, &y->i_knorm, 0),
          gpu_bind_buffer(c, 2, cs, 0), gpu_bind_buffer(c, 3, kv_addrs, 0);
      gpu_copy_bytes(c, 4, &gk, sizeof gk);
      gpu_run_kernel(c, groups, 1, 1, 128, 1, 1);
    }
  }
  size_t sel_off = (size_t)srow * (IDX_TOPK + 1) * 4;
  if (y->index_source && visible > 0) {
    // index keys live with the KV source of the same ratio (layer 20 for
    // ratio 1). Beyond CAND_TOP blocks, layer 20 keeps its best blocks as
    // candidates, and the later ratio-1 indexers score and select within them.
    int cand = y->ratio == 1 && visible > CAND_TOP * 8;
    for (int t0 = 0; t0 < m;
         t0 += sc_rows) {  // rows in tiles, as many as SC holds
      uint32_t rows = m - t0 < sc_rows ? m - t0 : sc_rows,
               seen = (pos + t0 + rows) / y->ratio;
      Index ix = {p32 + t0,
                  (uint32_t)y->ratio,
                  (uint32_t)opt.ctx,
                  cand && l > CAND_LAYER ? cand_words : 0,
                  opt.deepseek.packed_state_rows != 0,
                  src->kv_page_shift,
                  src->key_off};
      // Layer 20 writes once; later indexers reuse the same prompt row,
      // even when decoder compaction starts partway through a batch.
      size_t cand_off = (size_t)(srow + t0) * cand_words * 4;
      gpu_select_kernel(c, K_index_score);
      gpu_bind_buffer(c, 0, &QI, (size_t)(r0 + t0) * IDX_HEADS * IDX_DIM * 4),
          gpu_bind_buffer(c, 1, &IW, (size_t)(r0 + t0) * IDX_HEADS * 4);
      gpu_bind_buffer(c, 2, kv_addrs, 0), gpu_bind_buffer(c, 3, cs, 0),
          gpu_bind_buffer(c, 4, &SC, 0), gpu_copy_bytes(c, 5, &ix, sizeof ix);
      gpu_bind_buffer(c, 6, &CAND, cand_off);
      gpu_run_kernel(c, (seen + 255) / 256, rows, 1, 256, 1, 1);
      if (cand && l == CAND_LAYER) gpu_parallel_begin(c);
      if (cand && l == CAND_LAYER) {
        Index cx = ix;
        cx.cand = cand_words;
        gpu_select_kernel(c, K_cand_topk);
        gpu_bind_buffer(c, 0, &SC, 0), gpu_bind_buffer(c, 1, &CAND, cand_off),
            gpu_copy_bytes(c, 2, &cx, sizeof cx);
        gpu_run_kernel(c, rows, 1, 1, 1024, 1, 1);
      }
      gpu_select_kernel(c, K_index_topk);
      gpu_bind_buffer(c, 0, &SC, 0),
          gpu_bind_buffer(c, 1, &SEL,
                          sel_off + (size_t)t0 * (IDX_TOPK + 1) * 4),
          gpu_copy_bytes(c, 2, &ix, sizeof ix);
      gpu_bind_buffer(c, 3, &CAND, cand_off);
      gpu_run_kernel(c, rows, 1, 1, 1024, 1, 1);
      if (cand && l == CAND_LAYER) gpu_parallel_end(c);
    }
  }
  uint64_t comp_off = y->ratio ? src->comp_off : 0;
  uint32_t comp_shift = y->ratio ? src->kv_page_shift : 0;
  if (small_rows(m)) {  // one row or a verify pass, each as decoding runs it
    if (m == 1) {
      Att ar = {{p32, base, mod}, 0, visible > 0, packed, comp_off,
                comp_shift,       0};
      ar.first = window_lower(l, p32);
      attend_one(c, &Q, q, win, y->ratio ? kv_addrs : win, &SEL, sel_off,
                 &y->sink, cs, 0, &O, q, &ar);
    } else {
      AttTarget *tgt = (AttTarget *)ATGT.ptr + (size_t)l * FEW;
      const Buf *comp = y->ratio ? kv_addrs : win;
      for (int r = 0; r < m; r++) {
        Att ar = {{p32 + r, base, mod}, 0, visible > 0, packed, comp_off,
                  comp_shift,           0};
        ar.first = window_lower(l, p32 + r);
        size_t qr = q + (size_t)r * HEADS * HEAD_DIM * 4;
        size_t sr = sel_off + (size_t)r * (IDX_TOPK + 1) * 4;
        tgt[r] = (AttTarget){.q = Q.address + qr,
                             .ring = win->address,
                             .comp = comp->address,
                             .sel = SEL.address + sr,
                             .cs = cs->address,
                             .o = O.address + qr,
                             .at = ar};
      }
      attend_batch(c, l, m, &y->sink);
    }
  } else {  // many rows: on the matrix units, 32 heads per threadgroup, QB_ROWS
            // rows at a time
    for (int r = 0; r < m;) {
      uint32_t rows = m - r < QB_ROWS ? m - r : QB_ROWS, p = p32 + r;
      size_t qr = q + (size_t)r * HEADS * HEAD_DIM * 4;
      Att ar = {{p, base, mod}, 0, visible > 0, packed, comp_off,
                comp_shift,     0};
      // Prefix queries stay unchanged. Retained queries cannot read them.
      // Split at the boundary so first never exceeds a dispatched query
      // position.
      if (ced_active && l >= 20 && p < ced_first && p + rows > ced_first)
        rows = ced_first - p;
      ar.first = window_lower(l, p);
      gpu_select_kernel(c, K_q_rope);
      gpu_bind_buffer(c, 0, &Q, qr), gpu_bind_buffer(c, 1, cs, 0),
          gpu_bind_buffer(c, 2, &XB, 0), gpu_copy_bytes(c, 3, &p, 4);
      gpu_run_kernel(c, HEADS * HEAD_DIM / 256, rows, 1, 256, 1, 1);
      gpu_select_kernel(c, K_attend_m);
      gpu_bind_buffer(c, 0, &XB, 0), gpu_bind_buffer(c, 1, win, 0),
          gpu_bind_buffer(c, 2, y->ratio ? kv_addrs : win, 0);
      gpu_bind_buffer(c, 3, &SEL, sel_off + (size_t)r * (IDX_TOPK + 1) * 4),
          gpu_bind_buffer(c, 4, &y->sink, 0), gpu_bind_buffer(c, 5, &O, qr);
      gpu_copy_bytes(c, 6, &ar, sizeof ar);
      gpu_run_kernel(c, HEADS / 32, rows, 1, 256, 1, 1);
      r += rows;
    }
  }
  if (m > 1) gpu_parallel_begin(c);
  if (m > 1) {  // the batch's last positions become the ring
    // Saved server states can rewind BLOCK positions before continuing.
    uint32_t keep = m < RING ? m : RING;
    copy_rows(c, &WIN, 0, &y->ring, 0,
              (Copy){pos + m - keep, keep, base, mod, 0, RING}, K_copy_keys);
  }
  gpu_select_kernel(c, K_attn_out);
  gpu_bind_buffer(c, 0, &O, q), gpu_bind_buffer(c, 1, cs, 0),
      gpu_bind_buffer(c, 2, &O, q), gpu_copy_bytes(c, 3, &p32, 4);
  gpu_run_kernel(c, m * HEADS * HEAD_DIM / 256, 1, 1, 256, 1, 1);
  if (m > 1) gpu_parallel_end(c);
}

// Batched attention across m distinct sequences (deepseek_decode_rows): hoists
// compressor projections (c_wkv, c_wgate, i_wk) across all m rows and batches
// kv_window, sparse attention, and inverse RoPE across states.
static void attend_multi_states(GpuCommandBuffer *c, int l, int m, int srow) {
  Layer *y = &L[l], *src = &L[y->src];
  uint32_t packed = y->ratio && opt.deepseek.packed_state_rows;
  const Buf *cs = y->ratio ? &cs_comp : &cs_base;
  KvWinTarget *kwt = (KvWinTarget *)KWTGT.ptr + (size_t)l * FEW;
  uint32_t positions[FEW];
  for (int r = 0; r < m; r++) {
    positions[r] = (uint32_t)row_pos[r];
    kwt[r] = (KvWinTarget){.ring = row_state[r]->ring[l].address,
                           .win = {positions[r], 0, (uint32_t)RING},
                           .pad = 0};
  }
  gpu_select_kernel(c, K_kv_window_batch);
  gpu_bind_buffer(c, 0, &KV, 0);
  gpu_bind_buffer(c, 1, &y->kv_norm, 0);
  gpu_bind_buffer(c, 2, cs, 0);
  gpu_bind_buffer(c, 3, &KWTGT, (size_t)l * FEW * sizeof(KvWinTarget));
  gpu_run_kernel(c, (uint32_t)m, 1, 1, 512, 1, 1);

  if (y->kv_source) {
    size_t row2 = 2u * HEAD_DIM * 4;
    size_t half = (size_t)PENDING * HEAD_DIM * 4;
    if (y->ratio == 2) {
      products(c, 2,
               (Prod[]){{&y->c_wkv, &CK, row2, HEAD_DIM},
                        {&y->c_wgate, &CS, row2, HEAD_DIM}},
               m, &X, 0, DIM, 0);
    } else {
      linear(c, &y->c_wkv, m, &X, 0, DIM, &CK, row2, HEAD_DIM, 1);
    }
    int comp_rows[FEW];
    uint32_t comp_g0[FEW];
    int ncomp = 0;
    for (int r = 0; r < m; r++) {
      uint32_t p = positions[r];
      const Buf *cstate = &row_state[r]->cstate[l];
      const Buf *kv_addrs = &row_state[r]->kv.gpu_addrs;
      if (y->ratio == 2) {
        size_t src_off = (size_t)(2 + r) * HEAD_DIM * 4;
        Copy save = {p, 1, p, 1, 0, (uint32_t)PENDING};
        copy_rows(c, &CK, src_off, cstate, 0, save, K_copy_rows);
        copy_rows(c, &CS, src_off, cstate, half, save, K_copy_rows);
        if ((p & 1u) == 0) continue;
        Copy prev = {p - 1, 1, 0, (uint32_t)PENDING, p - 1, 1};
        copy_rows(c, cstate, 0, &CK, 0, prev, K_copy_rows);
        copy_rows(c, cstate, half, &CS, 0, prev, K_copy_rows);
        Copy curr = {0, 1, 0, 1, 0, 1};
        copy_rows(c, &CK, src_off, &CK, HEAD_DIM * 4, curr, K_copy_rows);
        copy_rows(c, &CS, src_off, &CS, HEAD_DIM * 4, curr, K_copy_rows);
        Groups gc = {2u,
                     p - 1,
                     0u,
                     opt.deepseek.packed_state_rows != 0,
                     y->comp_off,
                     y->kv_page_shift,
                     0};
        gpu_select_kernel(c, K_compress);
        gpu_bind_buffer(c, 0, &CK, 0);
        gpu_bind_buffer(c, 1, &CS, 0);
        gpu_bind_buffer(c, 2, &y->c_norm, 0);
        gpu_bind_buffer(c, 3, cs, 0);
        gpu_bind_buffer(c, 4, &LAT, (size_t)ncomp * HEAD_DIM * 4);
        gpu_bind_buffer(c, 5, kv_addrs, 0);
        gpu_copy_bytes(c, 6, &gc, sizeof gc);
        gpu_run_kernel(c, 1, 1, 1, 512, 1, 1);
        comp_rows[ncomp] = r;
        comp_g0[ncomp++] = p - 1;
      } else {
        Groups gc = {1u,
                     p,
                     (uint32_t)(2 + r),
                     opt.deepseek.packed_state_rows != 0,
                     y->comp_off,
                     y->kv_page_shift,
                     0};
        gpu_select_kernel(c, K_compress);
        gpu_bind_buffer(c, 0, &CK, 0);
        gpu_bind_buffer(c, 1, &CS, 0);
        gpu_bind_buffer(c, 2, &y->c_norm, 0);
        gpu_bind_buffer(c, 3, cs, 0);
        gpu_bind_buffer(c, 4, &LAT, (size_t)ncomp * HEAD_DIM * 4);
        gpu_bind_buffer(c, 5, kv_addrs, 0);
        gpu_copy_bytes(c, 6, &gc, sizeof gc);
        gpu_run_kernel(c, 1, 1, 1, 512, 1, 1);
        comp_rows[ncomp] = r;
        comp_g0[ncomp++] = p;
      }
    }
    if (ncomp > 0) {
      linear(c, &y->i_wk, ncomp, &LAT, 0, HEAD_DIM, &IK, 0, IDX_DIM, 1);
      for (int k = 0; k < ncomp; k++) {
        int r = comp_rows[k];
        Groups gk = {(uint32_t)y->ratio,
                     comp_g0[k],
                     0u,
                     opt.deepseek.packed_state_rows != 0,
                     y->key_off,
                     y->kv_page_shift,
                     0};
        gpu_select_kernel(c, K_index_key);
        gpu_bind_buffer(c, 0, &IK, (size_t)k * IDX_DIM * 4);
        gpu_bind_buffer(c, 1, &y->i_knorm, 0);
        gpu_bind_buffer(c, 2, cs, 0);
        gpu_bind_buffer(c, 3, &row_state[r]->kv.gpu_addrs, 0);
        gpu_copy_bytes(c, 4, &gk, sizeof gk);
        gpu_run_kernel(c, 1, 1, 1, 128, 1, 1);
      }
    }
  }

  if (y->index_source) {
    for (int r = 0; r < m; r++) {
      int visible = y->ratio ? (row_pos[r] + 1) / y->ratio : 0;
      if (visible <= 0) continue;
      int cand = y->ratio == 1 && visible > CAND_TOP * 8;
      size_t sel_off = (size_t)(srow + r) * (IDX_TOPK + 1) * 4;
      size_t cand_off = (size_t)(srow + r) * cand_words * 4;
      const Buf *kv_addrs = &row_state[r]->kv.gpu_addrs;
      Index ix = {positions[r],
                  (uint32_t)y->ratio,
                  (uint32_t)opt.ctx,
                  cand && l > CAND_LAYER ? (uint32_t)cand_words : 0u,
                  opt.deepseek.packed_state_rows != 0,
                  src->kv_page_shift,
                  src->key_off};
      gpu_select_kernel(c, K_index_score);
      gpu_bind_buffer(c, 0, &QI, (size_t)r * IDX_HEADS * IDX_DIM * 4);
      gpu_bind_buffer(c, 1, &IW, (size_t)r * IDX_HEADS * 4);
      gpu_bind_buffer(c, 2, kv_addrs, 0);
      gpu_bind_buffer(c, 3, cs, 0);
      gpu_bind_buffer(c, 4, &SC, 0);
      gpu_copy_bytes(c, 5, &ix, sizeof ix);
      gpu_bind_buffer(c, 6, &CAND, cand_off);
      gpu_run_kernel(c, ((uint32_t)visible + 255u) / 256u, 1, 1, 256, 1, 1);
      if (cand && l == CAND_LAYER) {
        Index cx = ix;
        cx.cand = (uint32_t)cand_words;
        gpu_select_kernel(c, K_cand_topk);
        gpu_bind_buffer(c, 0, &SC, 0);
        gpu_bind_buffer(c, 1, &CAND, cand_off);
        gpu_copy_bytes(c, 2, &cx, sizeof cx);
        gpu_run_kernel(c, 1, 1, 1, 1024, 1, 1);
      }
      gpu_select_kernel(c, K_index_topk);
      gpu_bind_buffer(c, 0, &SC, 0);
      gpu_bind_buffer(c, 1, &SEL, sel_off);
      gpu_copy_bytes(c, 2, &ix, sizeof ix);
      gpu_bind_buffer(c, 3, &CAND, cand_off);
      gpu_run_kernel(c, 1, 1, 1, 1024, 1, 1);
    }
  }

  uint64_t comp_off = y->ratio ? src->comp_off : 0;
  uint32_t comp_shift = y->ratio ? src->kv_page_shift : 0;
  AttTarget *tgt = (AttTarget *)ATGT.ptr + (size_t)l * FEW;
  for (int r = 0; r < m; r++) {
    int visible = y->ratio ? (row_pos[r] + 1) / y->ratio : 0;
    const Buf *ring = &row_state[r]->ring[l];
    const Buf *comp = y->ratio ? &row_state[r]->kv.gpu_addrs : ring;
    Att ar = {{positions[r], 0u, (uint32_t)RING},
              window_lower(l, positions[r]),
              visible > 0,
              packed,
              comp_off,
              comp_shift,
              0};
    size_t qr = (size_t)r * HEADS * HEAD_DIM * 4;
    size_t sr = (size_t)(srow + r) * (IDX_TOPK + 1) * 4;
    tgt[r] = (AttTarget){.q = Q.address + qr,
                         .ring = ring->address,
                         .comp = comp->address,
                         .sel = SEL.address + sr,
                         .cs = cs->address,
                         .o = O.address + qr,
                         .at = ar};
  }
  attend_batch(c, l, m, &y->sink);
  gpu_select_kernel(c, K_attn_out_batch);
  gpu_bind_buffer(c, 0, &O, 0);
  gpu_bind_buffer(c, 1, cs, 0);
  gpu_bind_buffer(c, 2, &O, 0);
  gpu_copy_bytes(c, 3, positions, (size_t)m * sizeof(uint32_t));
  gpu_run_kernel(c, HEADS * HEAD_DIM / 256, (uint32_t)m, 1, 256, 1, 1);
}

// Largest small-batch row count that fuses stream expansion into FP8
// projection; wider batches avoid extra register pressure in separate passes.
static constexpr int MV_HC_POST_MAX_M = 2;

// Multiplies an input matrix by a DIM-row weight and expands outputs into four
// hyper-connection residual streams.
static void linear_hc_post(GpuCommandBuffer *c, const Lin *w, int m,
                           const Buf *in, size_t in_off, uint32_t lda,
                           const Buf *mix, const Buf *res, size_t res_off,
                           const Buf *out) {
  if (small_rows(m) && m <= MV_HC_POST_MAX_M && w->s.obj != 0 && !w->group &&
      w->n == DIM) {
    MVM q = {mv_params(w, 1), (uint32_t)m, lda, DIM};
    uint32_t tgs = ((uint32_t)w->n * q.mv.split + 31u) / 32u;
    gpu_select_kernel(c, m == 1 ? K_mv_fp8_hc_post : K_mvm_fp8_hc_post);
    gpu_bind_buffer(c, 0, &w->w, 0);
    gpu_bind_buffer(c, 1, &w->s, 0);
    gpu_bind_buffer(c, 2, in, in_off);
    gpu_bind_buffer(c, 3, mix, 0);
    gpu_copy_bytes(c, 4, &q, m == 1 ? sizeof q.mv : sizeof q);
    gpu_bind_buffer(c, 5, res, res_off);
    gpu_bind_buffer(c, 6, out, 0);
    gpu_run_kernel(c, tgs, 1, 1, 256, 1, 1);
    return;
  }
  linear(c, w, m, in, in_off, lda, &AO, 0, DIM, 1);
  gpu_select_kernel(c, K_hc_post);
  gpu_bind_buffer(c, 0, &AO, 0), gpu_bind_buffer(c, 1, mix, 0),
      gpu_bind_buffer(c, 2, res, res_off), gpu_bind_buffer(c, 3, out, 0);
  gpu_run_kernel(c, DIM / 256, m, 1, 256, 1, 1);
}

static void attention(GpuCommandBuffer *c, const Batch *b, int l) {
  Layer *y = &L[l];
  int m = b->m;
  int pred_res = need_residual_pred(m, l);
  hc_mix(c, m, &HS, hs_off(b), y, 0, &MA, 0, &MF, mf_off(b),
         pred_res ? &XP : 0);
  if (pred_res) {  // decoding: this layer's experts predicted from the
                   // residual known before attention
    predict_residual(c, m, l);
    gpu_signal(c, event);
  }
  products(c, 2,
           (Prod[]){{&y->wq_a, &QA, 0, QRANK}, {&y->wkv, &KV, 0, HEAD_DIM}}, m,
           &XQ, 0, DIM, 1);
  uint32_t n = QRANK;
  int overlap_i_wproj = y->index_source && y->i_wproj.s.obj == 0;
  if (overlap_i_wproj) gpu_parallel_begin(c);
  gpu_select_kernel(c, K_rmsnorm);
  gpu_bind_buffer(c, 0, &QA, 0), gpu_bind_buffer(c, 1, &y->q_norm, 0),
      gpu_bind_buffer(c, 2, &QR, 0), gpu_bind_buffer(c, 3, &QRQ, 0),
      gpu_copy_bytes(c, 4, &n, 4);
  gpu_run_kernel(c, m, 1, 1, 1024, 1, 1);
  if (overlap_i_wproj) {
    linear(c, &y->i_wproj, m, &X, 0, DIM, &IW, 0, IDX_HEADS, 1);
    gpu_parallel_end(c);
  }
  products(c, y->index_source ? 2 : 1,
           (Prod[]){{&y->wq_b, &Q, 0, HEADS * HEAD_DIM},
                    {&y->i_wq_b, &QI, 0, IDX_HEADS * IDX_DIM}},
           m, &QRQ, 0, QRANK, 1);
  if (y->index_source && !overlap_i_wproj)
    linear(c, &y->i_wproj, m, &X, 0, DIM, &IW, 0, IDX_HEADS, 1);
  if (nrows > 1) {  // each row with its own sequence's state
    attend_multi_states(c, l, m, b->row);
  } else if (nrows == 1) {
    if (row_state[0] != bound) bind(row_state[0]);
    attend_rows(c, l, 1, row_pos[0], 0, b->row);
    if (active && active != bound) bind(active);
  } else {
    attend_rows(c, l, m, b->pos, 0, b->row);
  }
  linear(c, &y->wo_a, m, &O, 0, HEADS * HEAD_DIM, &OA, 0, OGROUPS * ORANK, 1);
  quant(c, &OA, &OA, (size_t)m * OGROUPS * ORANK);
  linear_hc_post(c, &y->wo_b, m, &OA, 0, OGROUPS * ORANK, &MA, &HS, hs_off(b),
                 &H1);
}

// The top k of each routing's experts per row, up to 3 routings of the same
// gate.n in one dispatch; weighted: also their weights. Rows inside image
// spans (IMG from row) select with the layers' bias_vl.
static void route_top(GpuCommandBuffer *c, int m, const Routing *r, int count,
                      int row) {
  struct {
    uint32_t k, stride, n, weighted;
  } rp[3];

  gpu_select_kernel(c, K_route);
  for (int j = 0; j < count; j++) {
    rp[j].k = r[j].k, rp[j].stride = r[j].stride,
    rp[j].n = (uint32_t)r[j].y->gate.n, rp[j].weighted = r[j].weighted;
    gpu_bind_buffer(c, 3 * j, r[j].lg, r[j].lg_off),
        gpu_bind_buffer(c, 3 * j + 1, &r[j].y->gate_bias, 0),
        gpu_bind_buffer(c, 3 * j + 2, r[j].out, r[j].off);
    gpu_bind_buffer(c, 10 + j, &r[j].y->gate_bias_vl, 0);
  }
  gpu_bind_buffer(c, 13, &IMG, (size_t)row);
  gpu_copy_bytes(c, 9, rp, count * sizeof rp[0]);
  gpu_run_kernel(c, m, count, 1, r[0].y->gate.n, 1, 1);
}

// The FFN's mix, the router (RT: 6 indices, then 6 weights at 8, per row)
// and predictions of the next layers' experts (their routers applied to this
// layer's FFN input; prediction a of row r at PR row s + a m + r): the
// products in one dispatch and the top-k in another, when the rows are few.
// Decoding predicts the next layer and the one after, for more time to read.
static void ffn_front(GpuCommandBuffer *c, const Batch *b, int l) {
  Layer *y = &L[l];
  int m = b->m;
  hc_mix(c, m, &H1, 0, y, 1, &MF, mf_off(b), &MA, 0, 0);
  Prod p[3] = {{&y->gate, &GL, 0, EXPERTS}};
  Routing r[3] = {{&GL, 0, y, &RT, 0, TOPK, 16, 1}};
  int n = 1, full = full_ahead(m);
  for (int a = 0; a < (full ? 2 : 1) && l + 1 + a < LAYERS; a++) {
    if (!prompt_pass && opt.routes_fd < 0 && step_layer_fast[l + 1 + a])
      continue;
    uint32_t k = !full || opt.routes_fd >= 0 ? PREDICT : a ? AHEAD : KEEP;
    p[n] =
        (Prod){&L[l + 1 + a].gate, &GP, (size_t)a * m * EXPERTS * 4, EXPERTS};
    r[n] = (Routing){
        &GP,     p[n].off, &L[l + 1 + a], &PR, (size_t)a * m * PREDICT * 4, k,
        PREDICT, 0};
    n++;
  }
  products(c, n, p, m, &X, 0, DIM, 0);
  route_top(c, m, r, n, b->row);
}

static void shared_expert(GpuCommandBuffer *c, int m, const Layer *y) {
  products(c, 2, (Prod[]){{&y->sh1, &SHG, 0, INTER}, {&y->sh3, &SHU, 0, INTER}},
           m, &XQ, 0, DIM, 1);
  gpu_select_kernel(c, K_swiglu);
  gpu_bind_buffer(c, 0, &SHG, 0), gpu_bind_buffer(c, 1, &SHU, 0),
      gpu_bind_buffer(c, 2, &SHH, 0);
  gpu_run_kernel(c, m * INTER / 256, 1, 1, 256, 1, 1);
  linear(c, &y->sh2, m, &SHH, 0, INTER, &SHO, 0, DIM, 1);
}

typedef struct {
  uint64_t p[3];
  uint32_t start, count;
} MoeTile;

// --substitute D (off by default; it changes the output): a decoded or
// prompt row's selected experts that have no slot give way to the block's
// resident, fully read experts with the highest selection keys, if such a key
// is at most D below the replaced one's, the lowest-ranked selected expert
// first: the selection becomes the top k of the keys with D added to those of
// the resident experts (the cache prior of Skliar et al., arXiv 2412.00099).
// The SUB_KEEP selected experts with the highest scores, which weigh most, are
// never replaced. The k weights then follow the router's
// formula for the experts used. z: the row's n router logits, idx: its k
// experts in key order (as the route kernel picks them); cl: the block's cache
// layer; read: experts that are read anyway, kept like those with a slot (or
// 0). Returns how many experts it replaced.
static constexpr int SUB_KEEP = 2;

static int substitute(int cl, const Layer *y, const float *z, int n, int *idx,
                      float *wts, int k, const char *read, int vl) {
  int missing = 0;
  for (int j = 0; j < k; j++)
    missing |= !expert_store_has_slot(experts_store, cl, idx[j]) &&
               !(read && read[idx[j]]);
  if (!missing) return 0;
  const float *bias = (const float *)(vl ? y->gate_bias_vl : y->gate_bias).ptr;
  float key[EXPERTS], sc[EXPERTS];
  int changed = 0, keep[8] = {0};
  for (int e = 0; e < n; e++) {  // as the route kernel computes them
    float u = expf(z[e]), v = 1 + u;
    sc[e] = sqrtf(z[e] > 20 ? z[e] : v == 1 ? u : logf(v) * u / (v - 1));
    key[e] = sc[e] + bias[e];
  }
  for (int p = 0; p < SUB_KEEP && p < k; p++) {
    int b = -1;
    for (int j = 0; j < k; j++)
      if (!keep[j] && (b < 0 || sc[idx[j]] > sc[idx[b]])) b = j;
    keep[b] = 1;
  }
  for (int j = k - 1; j >= 0; j--) {
    if (keep[j] || expert_store_has_slot(experts_store, cl, idx[j]) ||
        (read && read[idx[j]]))
      continue;
    int best = -1;
    for (int e = 0; e < n; e++) {
      int taken = 0;
      for (int i = 0; i < k; i++) taken |= idx[i] == e;
      if (!taken && key[e] >= key[idx[j]] - opt.deepseek.substitute &&
          (best < 0 || key[e] > key[best]) &&
          expert_store_is_ready(experts_store, cl, e))
        best = e;
    }
    if (best >= 0) idx[j] = best, changed++;
  }
  if (!changed) return 0;
  float sum = 0;
  for (int j = 0; j < k; j++) sum += sc[idx[j]];
  for (int j = 0; j < k; j++) wts[j] = sc[idx[j]] / (sum + 1e-20f) * 1.5f;
  return changed;
}

// A prompt batch's rows: an expert without a slot is read if some row
// cannot do without it (one of the row's SUB_KEEP highest scores, or no
// resident expert within D of its key); the rows' other selections of
// experts without a slot give way as a decoded row's do. The rows run in
// parallel, first to find the experts to read, then to substitute.
static int sub_layer, sub_row, sub_pass, sub_count[MB];
static char sub_read[EXPERTS];

static void substitute_row(void *ctx, size_t r) {
  (void)ctx;
  int *rt = (int *)RT.ptr + r * 16, idx[TOPK];
  float *rw = (float *)RT.ptr + r * 16 + 8, w[TOPK];
  const float *z = (const float *)GL.ptr + r * EXPERTS;
  int vl = ((const uint8_t *)IMG.ptr)[sub_row + r];
  if (sub_pass) {
    sub_count[r] = substitute(sub_layer, &L[sub_layer], z, EXPERTS, rt, rw,
                              TOPK, sub_read, vl);
    return;
  }
  memcpy(idx, rt, sizeof idx), memcpy(w, rw, sizeof w);
  substitute(sub_layer, &L[sub_layer], z, EXPERTS, idx, w, TOPK, 0, vl);
  for (int k = 0; k < TOPK; k++)
    if (!expert_store_has_slot(experts_store, sub_layer, idx[k]))
      sub_read[idx[k]] = 1;  // rows may race here: each stores 1
}

static void substitute_batch(int l, int m, int row) {
  sub_layer = l, sub_row = row, memset(sub_read, 0, sizeof sub_read);
  for (sub_pass = 0; sub_pass < 2; sub_pass++)
    threads_apply(m, THREADS_INITIATED, 0, substitute_row);
  for (int r = 0; r < m; r++) expert_stats()->substituted += sub_count[r];
}

// Row r's routed experts as its entries in ETAB (from eo) name them, in
// expert order (the reference sums them in that order), as a decoded row runs
// them; mf and hs: the row's offsets in MF and HS. With pm, only the experts
// with entries run, and their down products go to PARTS (see moe_parts).
static void experts_go(GpuCommandBuffer *c, int l, int r, size_t eo, size_t mf,
                       size_t hs, uint32_t pm) {
  gpu_select_kernel(c, gk[l].up ? gk[l].up : K_moe_up);
  gpu_bind_buffer(c, 0, &ETAB, eo),
      gpu_bind_buffer(c, 1, &XQ, (size_t)r * DIM * 4),
      gpu_bind_buffer(c, 2, &MH, (size_t)r * TOPK * INTER * 4);
  gpu_run_kernel(c, INTER / 32, TOPK, 1, 256, 1, 1);
  uint32_t n = TOPK, gg = gk[l].up != 0;  // GGUF: 8 rows of w2 per threadgroup,
                                          // two simdgroups per expert
  gpu_select_kernel(c, gg ? gk[l].down : K_moe_down);
  gpu_bind_buffer(c, 0, &ETAB, eo),
      gpu_bind_buffer(c, 1, &MH, (size_t)r * TOPK * INTER * 4),
      gpu_bind_buffer(c, 2, &SHO, (size_t)r * DIM * 4);
  gpu_bind_buffer(c, 3, &MF, mf),
      gpu_bind_buffer(c, 4, &H1, (size_t)r * HC * DIM * STREAM_BYTES),
      gpu_bind_buffer(c, 5, &HS, hs), gpu_copy_bytes(c, 6, &n, 4);
  gpu_copy_bytes(c, 7, &pm, 4),
      gpu_bind_buffer(c, 8, &PARTS, (size_t)r * DIM * 8 * 4);
  gpu_run_kernel(c, DIM / (gg ? 8 : 4), 1, 1, 32 * TOPK * (gg ? 2 : 1), 1, 1);
}

// Row r's routed experts (resident) into ETAB entries from eo, in expert
// order (the reference sums them in that order); with `ready` (by expert),
// only those whose ready is want, the others null.
static void fill_entries(GpuCommandBuffer *c, int l, size_t eo,
                         const int *experts, const float *weights,
                         const char *ready, int want) {
  int idx[TOPK];
  float wts[TOPK];
  memcpy(idx, experts, sizeof idx);
  memcpy(wts, weights, sizeof wts);
  for (int i = 1; i < TOPK; i++)
    for (int j = i; j > 0 && idx[j - 1] > idx[j]; j--) {
      int t = idx[j];
      idx[j] = idx[j - 1], idx[j - 1] = t;
      float u = wts[j];
      wts[j] = wts[j - 1], wts[j - 1] = u;
    }
  ExpertRef *ref = (ExpertRef *)(ETAB.ptr + eo);
  for (int k = 0; k < TOPK; k++) {
    uint32_t at[EXPERT_STORE_PARTS];
    int fresh;
    const Buf *b =
        !ready || ready[idx[k]] == want
            ? expert_store_get_buffer(experts_store, l, idx[k], at, &fresh)
            : 0;
    ref[k] = b ? (ExpertRef){{b->address + at[0], b->address + at[1],
                              b->address + at[2]},
                             wts[k],
                             0}
               : (ExpertRef){{0, 0, 0}, 0, 0};
    if (b && fresh) gpu_declare_read(c, b);
  }
}

// Row r's routed experts (resident) into its entries in ETAB, then their
// products.
static void encode_experts(GpuCommandBuffer *c, int l, int r,
                           const int *experts, const float *weights, size_t mf,
                           size_t hs) {
  size_t eo = (size_t)l * ETAB_STRIDE + (size_t)r * 256;
  fill_entries(c, l, eo, experts, weights, 0, 0);
  experts_go(c, l, r, eo, mf, hs, 0);
}

// Row r's routed experts from their parts in PARTS, as the down kernels
// would sum them, into the streams.
static void experts_sum(GpuCommandBuffer *c, int r, size_t mf, size_t hs) {
  uint32_t n = TOPK;
  gpu_select_kernel(c, K_moe_parts);
  gpu_bind_buffer(c, 0, &PARTS, (size_t)r * DIM * 8 * 4),
      gpu_bind_buffer(c, 1, &SHO, (size_t)r * DIM * 4),
      gpu_bind_buffer(c, 2, &MF, mf);
  gpu_bind_buffer(c, 3, &H1, (size_t)r * HC * DIM * STREAM_BYTES),
      gpu_bind_buffer(c, 4, &HS, hs), gpu_copy_bytes(c, 5, &n, 4);
  gpu_run_kernel(c, DIM / 256, 1, 1, 256, 1, 1);
}

// Batched reduction of m rows' expert parts in ascending expert-ID order.
static void experts_sum_m(GpuCommandBuffer *c, int m, size_t mf, size_t hs,
                          uint32_t topk, const Buf *mf_buf, const Buf *hs_buf) {
  gpu_select_kernel(c, K_moe_parts_m);
  gpu_bind_buffer(c, 0, &PARTS, 0);
  gpu_bind_buffer(c, 1, &SHO, 0);
  gpu_bind_buffer(c, 2, mf_buf, mf);
  gpu_bind_buffer(c, 3, &H1, 0);
  gpu_bind_buffer(c, 4, hs_buf, hs);
  gpu_copy_bytes(c, 5, &topk, sizeof topk);
  gpu_run_kernel(c, DIM / 256, (uint32_t)m, 1, 256, 1, 1);
}

// Packs m rows' routed experts (matching ready == want when ready is non-null)
// into ExpertGroup tiles of up to 4 pairs per expert at ETAB + eo, preserving
// each row's ascending expert-ID slot order. Returns the number of groups.
static int build_expert_groups(GpuCommandBuffer *c, int l, size_t eo, int m,
                               int topk, const int *rt, const float *rw,
                               const char *ready, int want) {
  uint32_t pair_key[FEW * TOPK];
  float pair_w[FEW * TOPK];
  int np = 0;
  for (int r = 0; r < m; r++) {
    int idx[TOPK];
    float wts[TOPK];
    for (int k = 0; k < topk; k++) {
      idx[k] = rt[r * 16 + k];
      wts[k] = rw[r * 16 + 8 + k];
    }
    for (int i = 1; i < topk; i++)
      for (int j = i; j > 0 && idx[j - 1] > idx[j]; j--) {
        int ti = idx[j];
        idx[j] = idx[j - 1], idx[j - 1] = ti;
        float tw = wts[j];
        wts[j] = wts[j - 1], wts[j - 1] = tw;
      }
    for (int k = 0; k < topk; k++) {
      if (ready && ready[idx[k]] != want) continue;
      pair_key[np] =
          ((uint32_t)idx[k] << 12) | ((uint32_t)r << 4) | (uint32_t)k;
      pair_w[np] = wts[k];
      np++;
    }
  }
  for (int i = 1; i < np; i++) {
    uint32_t key = pair_key[i];
    float w = pair_w[i];
    int j = i;
    while (j > 0 && pair_key[j - 1] > key) {
      pair_key[j] = pair_key[j - 1];
      pair_w[j] = pair_w[j - 1];
      j--;
    }
    pair_key[j] = key;
    pair_w[j] = w;
  }
  ExpertGroup *groups = (ExpertGroup *)(ETAB.ptr + eo);
  int ng = 0, i = 0;
  while (i < np) {
    int e = (int)(pair_key[i] >> 12);
    uint32_t at[EXPERT_STORE_PARTS];
    int fresh = 0;
    const Buf *b = expert_store_get_buffer(experts_store, l, e, at, &fresh);
    if (!b) die("missing held expert %d of layer %d", e, l);
    if (fresh) gpu_declare_read(c, b);
    uint64_t p0 = b->address + at[0], p1 = b->address + at[1],
             p2 = b->address + at[2];
    while (i < np && (int)(pair_key[i] >> 12) == e) {
      ExpertGroup g = {.p = {p0, p1, p2}};
      uint32_t cnt = 0;
      while (i < np && (int)(pair_key[i] >> 12) == e && cnt < 4u) {
        uint32_t key = pair_key[i];
        g.row[cnt] = (uint16_t)((key >> 4) & 0xFFu);
        g.slot[cnt] = (uint16_t)(key & 0xFu);
        g.weight[cnt] = pair_w[i];
        cnt++;
        i++;
      }
      g.count = cnt;
      groups[ng++] = g;
    }
  }
  return ng;
}

// Dispatches expert-grouped up and down kernels over ng ExpertGroup tiles at
// ETAB + eo, writing per-(row, slot) results into PARTS.
static void experts_go_grouped(GpuCommandBuffer *c, int l, size_t eo, int ng,
                               uint32_t topk) {
  if (ng <= 0) return;
  int gg = l < LAYERS && gk[l].up_g != 0;
  uint32_t grid_y = (uint32_t)ng;
  gpu_select_kernel(c, gg ? gk[l].up_g : K_moe_up_g);
  gpu_bind_buffer(c, 0, &ETAB, eo);
  gpu_bind_buffer(c, 1, &XQ, 0);
  gpu_bind_buffer(c, 2, &MH, 0);
  gpu_copy_bytes(c, 3, &topk, sizeof topk);
  gpu_run_kernel(c, INTER / 32, grid_y, 1, 256, 1, 1);
  gpu_select_kernel(c, gg ? gk[l].down_g : K_moe_down_g);
  gpu_bind_buffer(c, 0, &ETAB, eo);
  gpu_bind_buffer(c, 1, &MH, 0);
  gpu_bind_buffer(c, 2, &PARTS, 0);
  gpu_copy_bytes(c, 3, &topk, sizeof topk);
  gpu_run_kernel(c, DIM / 32, grid_y, 1, 256, 1, 1);
}

// Where routed_rows writes the entries of row r's experts that were still
// being read while the others ran, apart from those of the others.
static size_t late_entries(int l, int r) {
  return (size_t)(LAYERS + l) * ETAB_STRIDE + (size_t)r * 256;
}

// The experts that the pass's encoded GPU work still uses: they stay in the
// cache until that work has finished (held_release, once it has).
static struct {
  int layer, n, experts[EXPERTS];
} held;

// Bitmask of cache layers held via expert_store_hold_layer by the active pass.
static uint64_t held_layers;

static_assert(CACHE_LAYERS < 64, "held_layers bitmask covers all cache layers");

static void held_release(void) {
  if (held.n)
    expert_store_release(experts_store, held.layer, held.experts, held.n),
        held.n = 0;
  while (held_layers) {
    int l = __builtin_ctzll(held_layers);
    held_layers &= held_layers - 1;
    expert_store_release_layer(experts_store, l);
  }
}

// Holds all experts of cache layer l once for this pass's open GPU work.
static void hold_layer_if_needed(int l) {
  uint64_t bit = 1ull << l;
  if (!(held_layers & bit)) {
    expert_store_hold_layer(experts_store, l);
    held_layers |= bit;
  }
}

// Rebuilds cached GPU address table for reachable cache layer l when its
// slot-mapping generation has changed.
static void refresh_layer_addrs(int l, uint64_t gen) {
  if (layer_addr_gen[l] == gen) return;
  int count = l < LAYERS ? EXPERTS : DRAFT_EXPERTS;
  LayerExpertAddr *dst =
      (LayerExpertAddr *)LAYER_ADDRS.ptr + (size_t)l * EXPERTS;
  for (int e = 0; e < count; e++) {
    uint32_t at[EXPERT_STORE_PARTS];
    int fresh = 0;
    const Buf *b = expert_store_get_buffer(experts_store, l, e, at, &fresh);
    if (!b) die("reachable DeepSeek layer %d expert %d has no slot", l, e);
    dst[e] = (LayerExpertAddr){
        .p = {b->address + at[0], b->address + at[1], b->address + at[2]},
        .pad = 0};
  }
  layer_addr_gen[l] = gen;
}

// Requests layer l's experts and holds them; the experts being read.
static int hold_experts(int l, const int *experts, int n) {
  if (held.n) die("experts of layer %d are still held", held.layer);
  int reading = expert_store_hold(experts_store, l, experts, n);
  held.layer = l, held.n = n;
  memcpy(held.experts, experts, (size_t)n * sizeof *experts);
  return reading;
}

// Orders unique predicted experts for m rows starting at base_row in pr by
// descending batch frequency, then ascending best rank.
static int rank_predictions(const int *pr, int m, int base_row, int *out) {
  if (m == 1) {
    for (int k = 0; k < AHEAD; k++) out[k] = pr[base_row * PREDICT + k];
    return AHEAD;
  }
  uint8_t freq[EXPERTS] = {0};
  uint8_t best[EXPERTS];
  int n = 0;
  for (int k = 0; k < AHEAD; k++) {
    for (int r = 0; r < m; r++) {
      int e = pr[(base_row + r) * PREDICT + k];
      if (!freq[e]) {
        best[e] = (uint8_t)k;
        out[n++] = e;
      }
      freq[e]++;
    }
  }
  for (int i = 1; i < n; i++) {
    int e = out[i], j = i;
    while (j > 0 &&
           (freq[out[j - 1]] < freq[e] ||
            (freq[out[j - 1]] == freq[e] && best[out[j - 1]] > best[e])))
      out[j] = out[j - 1], j--;
    out[j] = e;
  }
  return n;
}

// The read-aheads of m <= FEW decoded rows after layer l's routing, from
// the predictions pr for the next two layers (see AHEAD; row r's at
// r PREDICT and (m + r) PREDICT), while fewer than m INFLIGHT are reading.
static void read_ahead(int l, int m, const int *pr) {
  int keep[FEW * KEEP], next[FEW * AHEAD], after[FEW * AHEAD], nk = 0;
  for (int r = 0; r < m; r++)
    for (int k = 0; k < KEEP; k++) keep[nk++] = pr[r * PREDICT + k];
  int nnext = rank_predictions(pr, m, 0, next);
  int nafter = rank_predictions(pr, m, m, after);
  int inflight = INFLIGHT * m;
  if (l + 1 < LAYERS && !step_layer_fast[l + 1]) {
    expert_store_cancel_read_aheads(experts_store, l + 1, keep, nk);
    expert_store_read_ahead(experts_store, l + 1, next, nnext, inflight);
  }
  if (l + 2 < LAYERS && !step_layer_fast[l + 2])
    expert_store_read_ahead(experts_store, l + 2, after, nafter, inflight);
}

static void read_residual_ahead(int layer, const int *keep, int nkeep,
                                const int *first, int nfirst, int inflight) {
  expert_store_cancel_read_aheads(experts_store, layer, keep, nkeep);
  expert_store_read_ahead(experts_store, layer, first, nfirst, inflight);
}

// A batch's read-aheads after layer l's routing: the next layer's experts
// that the rows' top `ahead` predictions pr name (every expert if ahead >
// PREDICT), while fewer than `inflight` prefetches are reading.
static void read_ahead_rows(int m, int l, const int *pr, int ahead,
                            int inflight) {
  if (l + 1 >= LAYERS) return;
  char want[EXPERTS] = {0};
  int list[EXPERTS], nl = 0;
  if (ahead > PREDICT) memset(want, 1, sizeof want);  // every expert
  for (int r = 0; r < m && ahead <= PREDICT; r++)
    for (int k = 0; k < ahead; k++) want[pr[r * PREDICT + k]] = 1;
  for (int e = 0; e < EXPERTS; e++)
    if (want[e]) list[nl++] = e;
  expert_store_read_ahead(experts_store, l + 1, list, nl, inflight);
}

// The experts each decoded row chose in the model's layers, where each one
// was (0 in memory, 1 read ahead, 2 late, 3 substituted, 4 from the SSD) and
// the decode step that chose them, for the live view (deepseek_read_routes).
// The router's results are on the CPU already: recording them is a copy.
static uint16_t route_id[FEW][LAYERS][TOPK];
static uint8_t route_from[FEW][LAYERS][TOPK];
static uint64_t route_step[FEW][LAYERS], route_steps;

int deepseek_read_routes(int row, uint16_t *id, uint8_t *from) {
  if (row < 0 || row >= FEW || !route_steps) return 0;
  for (int l = 0; l < LAYERS; l++)
    if (route_step[row][l] != route_steps)
      return 0;  // the row did not run every layer in the latest step
  memcpy(id, route_id[row], sizeof route_id[row]);
  memcpy(from, route_from[row], sizeof route_from[row]);
  return 1;
}

// The routed experts of m <= FEW rows (RT), each as decoding runs it. With
// may_split, while some are still being read, those in memory run first,
// their down products as parts (see moe_parts), in a command buffer of their
// own; the others and the rows' sums follow once they are in. No command
// buffer is open while it waits; it leaves the last one open for the caller
// to add to and commit. approx: see substitute.
// Credits the near misses of a decoded layer l's m rows: each row's
// NEAR_MISSES highest router logits (GL) among the experts no row selected
// (used), each expert once.
static void near_misses(int l, int m, const char *used) {
  int list[EXPERTS], n = 0;
  char listed[EXPERTS] = {0};
  for (int r = 0; r < m; r++) {
    const float *lg = (const float *)GL.ptr + (size_t)r * EXPERTS;
    int top[NEAR_MISSES], nt = 0;  // the highest so far, highest first
    for (int e = 0; e < EXPERTS; e++) {
      if (used[e] || (nt == NEAR_MISSES && !(lg[e] > lg[top[nt - 1]])))
        continue;
      int k = nt < NEAR_MISSES ? nt++ : nt - 1;
      for (; k > 0 && lg[e] > lg[top[k - 1]]; k--) top[k] = top[k - 1];
      top[k] = e;
    }
    for (int k = 0; k < nt; k++)
      if (!listed[top[k]]) listed[top[k]] = 1, list[n++] = top[k];
  }
  expert_store_credit_near_misses(experts_store, l, list, n);
}

static void routed_rows(GpuCommandBuffer *c, const Batch *b, int l, int ahead,
                        int inflight, int approx, int may_split) {
  int m = b->m, *rt = (int *)RT.ptr, need[EXPERTS], nn = 0, nready = 0,
      chosen[FEW * TOPK];
  float *rw = (float *)RT.ptr;
  char used[EXPERTS] = {0}, ready[EXPERTS] = {0};
  for (int r = 0; approx && r < m; r++) {
    memcpy(chosen + r * TOPK, rt + r * 16, TOPK * sizeof *chosen);
    expert_stats()->substituted +=
        substitute(l, &L[l], (const float *)GL.ptr + (size_t)r * EXPERTS,
                   EXPERTS, rt + r * 16, rw + r * 16 + 8, TOPK, 0,
                   ((const uint8_t *)IMG.ptr)[b->row + r]);
  }
  uint64_t *tally[] = {&expert_stats()->row_ssd, &expert_stats()->row_own,
                       &expert_stats()->row_ahead, &expert_stats()->row_late,
                       &expert_stats()->row_sub};
  int record =
      !prompt_pass && l < LAYERS;  // the model's own layers, in decode steps
  for (int r = 0; r < m; r++)
    for (int k = 0; k < TOPK;
         k++) {  // each row's selections, by where their experts are now
      int e = rt[r * 16 + k];
      used[e] = 1;
      int where = approx && e != chosen[r * TOPK + k]
                      ? 4
                      : expert_store_locate(experts_store, l, e);
      (*tally[where])++;
      if (record &&
          b->row + r <
              FEW) {  // tally's order (from the SSD first) to route_from's
        route_id[b->row + r][l][k] = (uint16_t)e,
                          route_from[b->row + r][l][k] =
                              (uint8_t)((where + 4) % 5);
        route_step[b->row + r][l] = route_steps;
      }
    }
  for (int e = 0; e < EXPERTS; e++)
    if (used[e]) need[nn++] = e;
  expert_stats()->row_unique += nn;
  double t0 = now();
  int reading = hold_experts(
      l, need, nn);  // this layer's reads first, then the predicted ones
  int early_done = 0;
  double te = 0;
  if (may_split && !reading && l < LAYERS - 1) {
    int ready_all = 1;
    for (int i = 0; i < nn; i++)
      if (!expert_store_is_ready(experts_store, l, need[i])) {
        ready_all = 0;
        break;
      }
    if (ready_all) {
      // All experts for layer l are already resident and ready: submit them
      // before read-ahead bookkeeping so the GPU stays busy while the CPU
      // handles stale prefetches, near misses, and upcoming reads. The next
      // layer's front commits only after routed_rows returns, so GL and PR
      // stay valid throughout.
      double ts_enc = now();
      *c = gpu_begin(gpu);
      if (m == 1) {
        encode_experts(c, l, 0, rt, rw + 8, mf_off(b), hs_off(b));
      } else {
        size_t eo = (size_t)l * ETAB_STRIDE;
        int ng = build_expert_groups(c, l, eo, m, TOPK, rt, rw, NULL, 0);
        experts_go_grouped(c, l, eo, ng, TOPK);
        experts_sum_m(c, m, mf_off(b), hs_off(b), TOPK, &MF, &HS);
      }
      model_commit(c);
      te = now() - ts_enc;
      early_done = 1;
    }
  }
  // The routing is known: this layer's read-aheads that it did not select and
  // that no reader has started give the SSD back to the next layers'.
  expert_store_cancel_read_aheads(experts_store, l, need, nn);
  expert_store_unprotect_read_aheads(experts_store, l);
  if (!prompt_pass && l < LAYERS)
    near_misses(l, m,
                used);  // after this layer's victims, before the read-aheads'
  // The GPU idles until the reads are in: its clock stays up for as long as
  // the last wait for reads took per read.
  if (reading) keep_clock(reading * read_wait_per_read);
  if (full_ahead(m))
    read_ahead(l, m, (const int *)PR.ptr);
  else
    read_ahead_rows(m, l, (const int *)PR.ptr, ahead, inflight);
  if (early_done) {
    double t1 = now();
    phase_s[3] += (t1 - t0) - te, phase_s[4] -= (t1 - t0) - te;
    return;
  }
  for (int i = 0; i < nn; i++)
    nready += ready[need[i]] = expert_store_is_ready(experts_store, l, need[i]);
  int split = may_split && nready > 0 && nready < nn;
  if (split) {
    *c = gpu_begin(gpu);
    if (m == 1) {
      size_t eo = (size_t)l * ETAB_STRIDE;
      fill_entries(c, l, eo, rt, rw + 8, ready, 1);
      experts_go(c, l, 0, eo, mf_off(b), hs_off(b), 1);
    } else {
      size_t eo = (size_t)l * ETAB_STRIDE;
      int ng = build_expert_groups(c, l, eo, m, TOPK, rt, rw, ready, 1);
      experts_go_grouped(c, l, eo, ng, TOPK);
    }
    model_commit(c);
  }
  double t1 = now();
  expert_store_wait_for_reads(experts_store, l, need, nn);
  if (reading) read_wait_per_read = (now() - t1) / reading;
  phase_s[3] += t1 - t0, phase_s[2] += now() - t1, phase_s[4] -= now() - t0;
  *c = gpu_begin(gpu);
  if (m == 1) {
    size_t mf = mf_off(b), hs = hs_off(b);
    if (!split) {
      encode_experts(c, l, 0, rt, rw + 8, mf, hs);
    } else {
      fill_entries(c, l, late_entries(l, 0), rt, rw + 8, ready, 0);
      experts_go(c, l, 0, late_entries(l, 0), mf, hs, 1);
      experts_sum(c, 0, mf, hs);
    }
  } else {
    size_t eo =
        split ? (size_t)(LAYERS + l) * ETAB_STRIDE : (size_t)l * ETAB_STRIDE;
    int ng =
        build_expert_groups(c, l, eo, m, TOPK, rt, rw, split ? ready : NULL, 0);
    experts_go_grouped(c, l, eo, ng, TOPK);
    experts_sum_m(c, m, mf_off(b), hs_off(b), TOPK, &MF, &HS);
  }
}

// A batch's routed experts: the (row, expert) pairs grouped by expert, in
// tiles of up to 32 pairs of one expert (64 for the GGUF codes).
// The next layer's experts that the rows' top `ahead` predictions name are
// read ahead (see read_ahead_rows), while fewer than `inflight` prefetches
// are reading.
static void routed_batch(GpuCommandBuffer *c, const Batch *b, int l, int ahead,
                         int inflight, int approx) {
  if (small_rows(b->m)) {  // a short prompt: each row as decoding runs it
    routed_rows(c, b, l, ahead, inflight, approx, 0);
    return;
  }
  int m = b->m, count[EXPERTS] = {0}, start[EXPERTS], fill[EXPERTS] = {0},
      need[EXPERTS], nn = 0, nready = 0;
  char ready[EXPERTS] = {0};
  const int *rt = (const int *)RT.ptr;
  const float *rw = (const float *)RT.ptr;
  if (approx) substitute_batch(l, m, b->row);
  for (int r = 0; r < m; r++)
    for (int k = 0; k < TOPK; k++) count[rt[r * 16 + k]]++;
  for (int e = 0, s = 0; e < EXPERTS; e++) {
    start[e] = s, s += count[e];
    if (count[e]) need[nn++] = e;
  }
  double t0 = now();
  hold_experts(l, need, nn);
  expert_store_unprotect_read_aheads(experts_store, l);
  if (full_ahead(m))
    read_ahead(l, m, (const int *)PR.ptr);
  else {
    int skip = 0;
    // At the boundary, discarded rows cannot justify reads for the next layer.
    if (ced_active && ced_compact && l + 1 > 20 && ced_first > (uint32_t)b->pos)
      skip = ced_first - b->pos < (uint32_t)m ? (int)ced_first - b->pos : m;
    if (skip < m)
      read_ahead_rows(m - skip, l, (const int *)PR.ptr + skip * PREDICT, ahead,
                      inflight);
  }
  // Pack pair tables on CPU while SSD reads run in the background.
  int *ptok = (int *)PTOK.ptr, *tp = (int *)TP.ptr;
  float *pw = (float *)PW.ptr;
  for (int r = 0; r < m; r++) {
    int ek[TOPK], qk[TOPK];
    for (int k = 0; k < TOPK; k++) {
      int e = rt[r * 16 + k], q = start[e] + fill[e]++;
      ptok[q] = r, pw[q] = rw[r * 16 + 8 + k];
      ek[k] = e, qk[k] = q;
    }
    for (int i = 1; i < TOPK; i++)  // the row's pairs in expert order
      for (int j = i; j > 0 && ek[j - 1] > ek[j]; j--) {
        int t = ek[j];
        ek[j] = ek[j - 1], ek[j - 1] = t;
        t = qk[j];
        qk[j] = qk[j - 1], qk[j - 1] = t;
      }
    memcpy(tp + r * TOPK, qk, sizeof qk);
  }
  for (int i = 0; i < nn; i++)
    nready += ready[need[i]] = expert_store_is_ready(experts_store, l, need[i]);
  // Two-wave execution overlaps ready experts on GPU with remaining SSD reads
  // when no other pass can overwrite shared XH/MHH/YK across the wait.
  int split = !other_passes && nready > 0 && nready < nn;
  MoeTile *tiles = (MoeTile *)TILES.ptr;
  int nt1 = 0, gg = gk[l].up != 0, per = gg ? 64 : 32;
  uint32_t np = (uint32_t)m * TOPK;
  if (split) {
    *c = gpu_begin(gpu);
    for (int i = 0; i < nn; i++) {
      int e = need[i], fresh;
      if (!ready[e]) continue;
      uint32_t at[EXPERT_STORE_PARTS];
      const Buf *slot =
          expert_store_get_buffer(experts_store, l, e, at, &fresh);
      if (fresh) gpu_declare_read(c, slot);
      for (int off = 0; off < count[e]; off += per)
        tiles[nt1++] =
            (MoeTile){{slot->address + at[0], slot->address + at[1],
                       slot->address + at[2]},
                      (uint32_t)(start[e] + off),
                      (uint32_t)(count[e] - off < per ? count[e] - off : per)};
    }
    gpu_select_kernel(c, gg ? K_gg_gather : K_gather_mxfp4);
    gpu_bind_buffer(c, 0, &XQ, 0), gpu_bind_buffer(c, 1, &PTOK, 0),
        gpu_bind_buffer(c, 2, &XH, 0);
    gpu_run_kernel(c, DIM / 4 / 256, np, 1, 256, 1, 1);
    gpu_select_kernel(c, gg ? gk[l].up_m : K_moe_up_m_q);
    gpu_bind_buffer(c, 0, &TILES, 0), gpu_bind_buffer(c, 1, &XH, 0),
        gpu_bind_buffer(c, 2, &PW, 0), gpu_bind_buffer(c, 3, &MHH, 0),
        gpu_copy_bytes(c, 4, &np, 4);
    gpu_run_kernel(c, (uint32_t)nt1, INTER / 64, 1, 128, 1, 1);
    gpu_select_kernel(c, gg ? gk[l].down_m : K_moe_down_m);
    gpu_bind_buffer(c, 0, &TILES, 0), gpu_bind_buffer(c, 1, &MHH, 0),
        gpu_bind_buffer(c, 2, &YK, 0), gpu_copy_bytes(c, 3, &np, 4);
    gpu_run_kernel(c, (uint32_t)nt1, DIM / 128, 1, 128, 1, 1);
    model_commit(c);
  }
  double t1 = now();
  expert_store_wait_for_reads(experts_store, l, need, nn);
  phase_s[3] += t1 - t0, phase_s[2] += now() - t1, phase_s[4] -= now() - t0;
  *c = gpu_begin(gpu);
  int nt2 = 0;
  MoeTile *tiles2 = tiles + nt1;
  size_t tiles_off = (size_t)nt1 * sizeof(MoeTile);
  for (int i = 0; i < nn; i++) {
    int e = need[i], fresh;
    if (split && ready[e]) continue;
    uint32_t at[EXPERT_STORE_PARTS];
    const Buf *slot = expert_store_get_buffer(experts_store, l, e, at, &fresh);
    if (fresh) gpu_declare_read(c, slot);
    for (int off = 0; off < count[e]; off += per)
      tiles2[nt2++] = (MoeTile){
          {slot->address + at[0], slot->address + at[1], slot->address + at[2]},
          (uint32_t)(start[e] + off),
          (uint32_t)(count[e] - off < per ? count[e] - off : per)};
  }
  if (!split) {
    // Native MXFP4 scales by 128 for exact FP16 storage of small activations.
    gpu_select_kernel(c, gg ? K_gg_gather : K_gather_mxfp4);
    gpu_bind_buffer(c, 0, &XQ, 0), gpu_bind_buffer(c, 1, &PTOK, 0),
        gpu_bind_buffer(c, 2, &XH, 0);
    gpu_run_kernel(c, DIM / 4 / 256, np, 1, 256, 1, 1);
  }
  if (nt2 > 0) {
    gpu_select_kernel(c, gg ? gk[l].up_m : K_moe_up_m_q);
    gpu_bind_buffer(c, 0, &TILES, tiles_off), gpu_bind_buffer(c, 1, &XH, 0),
        gpu_bind_buffer(c, 2, &PW, 0), gpu_bind_buffer(c, 3, &MHH, 0),
        gpu_copy_bytes(c, 4, &np, 4);
    gpu_run_kernel(c, (uint32_t)nt2, INTER / 64, 1, 128, 1, 1);
    gpu_select_kernel(c, gg ? gk[l].down_m : K_moe_down_m);
    gpu_bind_buffer(c, 0, &TILES, tiles_off), gpu_bind_buffer(c, 1, &MHH, 0),
        gpu_bind_buffer(c, 2, &YK, 0), gpu_copy_bytes(c, 3, &np, 4);
    gpu_run_kernel(c, (uint32_t)nt2, DIM / 128, 1, 128, 1, 1);
  }
  gpu_select_kernel(c, K_moe_combine);
  gpu_bind_buffer(c, 0, &YK, 0), gpu_bind_buffer(c, 1, &TP, 0),
      gpu_bind_buffer(c, 2, &SHO, 0), gpu_bind_buffer(c, 3, &MF, mf_off(b));
  gpu_bind_buffer(c, 4, &H1, 0), gpu_bind_buffer(c, 5, &HS, hs_off(b));
  gpu_run_kernel(c, DIM / 256, m, 1, 256, 1, 1);
}

// ---- the draft's inputs ----

// The attention input of layers TARGET to TARGET + 2 (the mean of the
// streams), from max(batch start, end - keep) through the whole batch.
// Prefill retains its request tail. Decoding passes end=keep=1 to anchor
// storage at row zero while capturing every verification row.
static void capture(GpuCommandBuffer *c, const Batch *b, int l, int end,
                    int keep) {
  int first = end - keep, r0 = b->row > first ? b->row : first,
      r1 = b->row + b->m;
  if (!opt.draft || l < TARGET || r1 <= r0) return;
  uint32_t part = l - TARGET;
  gpu_select_kernel(c, K_hc_mean);
  gpu_bind_buffer(c, 0, &HS, (size_t)r0 * HC * DIM * STREAM_BYTES),
      gpu_bind_buffer(c, 1, &MAINH, (size_t)(r0 - first) * 3 * DIM * 4);
  gpu_copy_bytes(c, 2, &part, 4);
  gpu_run_kernel(c, DIM / 256, r1 - r0, 1, 256, 1, 1);
}

// The draft stages' window keys come from MAINH: main_x =
// main_norm(main_proj(main_hidden)), then each stage's wkv, kv_norm, RoPE and
// FP8. draft_inputs: main_x of rows of MAINH into MXQ, in the open buffer.
static void draft_inputs(GpuCommandBuffer *c, int rows) {
  quant(c, &MAINH, &MAINH, (size_t)rows * 3 * DIM);
  linear(c, &main_proj, rows, &MAINH, 0, 3 * DIM, &MXA, 0, DIM, 1);
  uint32_t n = DIM;
  gpu_select_kernel(c, K_rmsnorm);
  gpu_bind_buffer(c, 0, &MXA, 0), gpu_bind_buffer(c, 1, &main_norm, 0),
      gpu_bind_buffer(c, 2, &MXN, 0), gpu_bind_buffer(c, 3, &MXQ, 0),
      gpu_copy_bytes(c, 4, &n, 4);
  gpu_run_kernel(c, rows, 1, 1, 1024, 1, 1);
}

// Rows r0 .. r0 + rows - 1 of KV into ring at positions p0 ...
static void draft_window(GpuCommandBuffer *c, const Buf *ring, int r0, int rows,
                         int p0, int d) {
  Win wp = {(uint32_t)p0, 0, WINDOW};
  gpu_select_kernel(c, K_kv_window);
  gpu_bind_buffer(c, 0, &KV, (size_t)r0 * HEAD_DIM * 4),
      gpu_bind_buffer(c, 1, &D[d].kv_norm, 0),
      gpu_bind_buffer(c, 2, &cs_base, 0), gpu_bind_buffer(c, 3, ring, 0);
  gpu_copy_bytes(c, 4, &wp, sizeof wp);
  gpu_run_kernel(c, rows, 1, 1, 512, 1, 1);
}

// Each stage's window keys of positions p0 .. p0 + rows - 1 of the sequence
// in use, from MAINH's first rows.
static void draft_keys(GpuCommandBuffer *c, int rows, int p0) {
  work_capacity(rows);
  *c = gpu_begin(gpu);
  draft_inputs(c, rows);
  for (int d = 0; d < DRAFTS; d++) {
    linear(c, &D[d].wkv, rows, &MXQ, 0, DIM, &KV, 0, HEAD_DIM, 1);
    draft_window(c, &D[d].ring, 0, rows, p0, d);
  }
  model_commit(c);
  model_sync();
}

// Encodes draft-stage window key updates for m committed step rows into the
// open command buffer c, targeting each row's state when nrows > 0 or active
// state at pos otherwise.
static void draft_encode_step(GpuCommandBuffer *c, int m, int pos) {
  draft_inputs(c, m);
  for (int d = 0; d < DRAFTS; d++) {
    linear(c, &D[d].wkv, m, &MXQ, 0, DIM, &KV, 0, HEAD_DIM, 1);
    if (nrows)
      for (int r = 0; r < m; r++)
        draft_window(c, &row_state[r]->dring[d], r, 1, row_pos[r], d);
    else
      draft_window(c, &D[d].ring, 0, m, pos, d);
  }
}

// ---- decoding: one token ----

// The tokens' embedding rows into EROW, then (embed_encode) into the streams;
// a position of an image span (a negative token, at position pos + i) takes
// its row from the image (image_row).
static const uint16_t *image_row(int pos);

static void embed_read(const int *tokens, int m, int row, int pos) {
  int64_t stack_t[FEW];
  int64_t *t =
      m <= FEW ? stack_t : memory_host_alloc_required(work_slot, (size_t)m * 8);
  for (int i = 0; i < m; i++) t[i] = tokens[i] < 0 ? IMAGE_TOKEN : tokens[i];
  io_read_rows(embed_t.fd, embed_t.off, DIM * 2, t, m, EROW.ptr);
  if (m > FEW) memory_host_free(work_slot, t);
  for (int i = 0; i < m;
       i++) {  // layer 0 collapses the identical streams with (1, 0, 0, 0)
    if (tokens[i] < 0)
      memcpy(EROW.ptr + (size_t)i * DIM * 2, image_row(pos + i), DIM * 2);
    float *pre = (float *)MF.ptr + (size_t)(row + i) * MIX;
    pre[0] = 1, pre[1] = pre[2] = pre[3] = 0;
  }
}

static void embed_encode(GpuCommandBuffer *c, int m, int row) {
  gpu_select_kernel(c, K_embed);
  gpu_bind_buffer(c, 0, &EROW, 0),
      gpu_bind_buffer(c, 1, &HS, (size_t)row * HC * DIM * STREAM_BYTES);
  gpu_run_kernel(c, DIM / 256, m, 1, 256, 1, 1);
}

static void embed_rows(GpuCommandBuffer *c, const int *tokens, int m, int row,
                       int pos, int sync_after) {
  embed_read(tokens, m, row, pos);
  *c = gpu_begin(gpu);
  embed_encode(c, m, row);
  model_commit(c);
  if (sync_after) model_sync();
}

// A prompt's or a step's Engram rows, read in the background, layer 1's
// first; each group is left when its table's rows are in.
typedef struct {
  const int64_t (*rows)[2][ENGRAM_ROWS];
  int n;
  ThreadsGroup *read[2];
  MemorySlot *owner;
  uint64_t reserved;
  // Where the reader writes, chosen by the pass that started it.
  uint8_t *codes[2], *scales[2];
} Rows;

static uint64_t row_scratch(int rows) {
  return (uint64_t)rows * ENGRAM_ROWS * 8 +
         io_read_rows_memory(rows * ENGRAM_ROWS);
}

static void rows_begin(Rows *rows) {
  for (int e = 0; e < 2; e++)
    rows->codes[e] = (uint8_t *)EC[e].ptr,
    rows->scales[e] = (uint8_t *)ES[e].ptr;
  rows->owner = work_slot;
  rows->reserved = row_scratch(rows->n);
  if (rows->owner && !memory_wait_for_claim(rows->owner, rows->reserved))
    die("model-memory budget cannot fit Engram read workspace");
}

static void rows_end(Rows *rows) {
  if (rows->owner) memory_release(rows->owner, rows->reserved);
}

static void read_rows(void *ctx) {
  Rows *r = ctx;
  for (int e = 0; e < 2; e++)
    engram_read(e, r->rows, r->n, r->codes[e], r->scales[e]),
        threads_group_leave(r->read[e]);
}

// Everything of layer l before its routed experts, into the open command
// buffer: the router signals the returned value, then the shared expert runs
// while the CPU routes.
static uint64_t front_encode(GpuCommandBuffer *c, const Batch *b, int l) {
  if (l == 0) embed_encode(c, b->m, b->row);  // the rows embed_read read
  if (l == 1 || l == 14) {
    engram(c, b, l);
    if (opt.dump_fd >= 0) {  // the streams after the Engram lookup
      model_commit(c);
      model_sync();
      if (write(opt.dump_fd, stream_floats(&HS, 0, HC * DIM), HC * DIM * 4) < 0)
        die("dump failed");
      *c = gpu_begin(gpu);
    }
  }
  capture(c, b, l, 1, 1);
  attention(c, b, l);
  ffn_front(c, b, l);
  uint64_t v = gpu_signal(c, event);
  shared_expert(c, b->m, &L[l]);
  return v;
}

static uint64_t layer_front(GpuCommandBuffer *c, const Batch *b, int l) {
  *c = begin_ds_cmd(b->m);
  uint64_t v = front_encode(c, b, l);
  model_commit(c);
  return v;
}

// Layer l's front, encoded now into a detached command buffer, which joins the
// queue when it is committed; *signal: as front_encode returns.
static GpuCommandBuffer front_ahead(const Batch *b, int l, uint64_t *signal) {
  GpuCommandBuffer front = begin_ds_detached(b->m);
  *signal = front_encode(&front, b, l);
  return front;
}

// Encodes one full backbone layer (front + GPU-side resident routed experts)
// into the open command buffer with zero CPU-GPU synchronization.
static void encode_fast_layer(GpuCommandBuffer *c, const Batch *b, int l) {
  if (l == 0) embed_encode(c, b->m, b->row);
  if (l == 1 || l == 14) engram(c, b, l);
  capture(c, b, l, 1, 1);
  attention(c, b, l);
  ffn_front(c, b, l);
  shared_expert(c, b->m, &L[l]);
  size_t eo = (size_t)l * ETAB_STRIDE;
  size_t addr_off = (size_t)l * EXPERTS * sizeof(LayerExpertAddr);
  size_t rt_off = (size_t)l * FEW * 16 * sizeof(int);
  if (b->m == 1) {
    uint32_t topk = TOPK;
    gpu_select_kernel(c, K_resolve_experts_row);
    gpu_bind_buffer(c, 0, &RT, 0);
    gpu_bind_buffer(c, 1, &LAYER_ADDRS, addr_off);
    gpu_bind_buffer(c, 2, &ETAB, eo);
    gpu_bind_buffer(c, 3, &FAST_RT, rt_off);
    gpu_copy_bytes(c, 4, &topk, sizeof topk);
    gpu_run_kernel(c, 1, 1, 1, 32, 1, 1);
    experts_go(c, l, 0, eo, mf_off(b), hs_off(b), 0);
  } else {
    size_t ind_off = (size_t)l * 6 * sizeof(uint32_t);
    int gg = gk[l].up_g != 0;
    ResolveParams rp = {(uint32_t)b->m, TOPK, EXPERTS, INTER / 32,
                        DIM / 32,       1u,   1u};
    gpu_select_kernel(c, K_resolve_expert_groups);
    gpu_bind_buffer(c, 0, &RT, 0);
    gpu_bind_buffer(c, 1, &LAYER_ADDRS, addr_off);
    gpu_bind_buffer(c, 2, &ETAB, eo);
    gpu_bind_buffer(c, 3, &INDIRECT, ind_off);
    gpu_bind_buffer(c, 4, &FAST_RT, rt_off);
    gpu_copy_bytes(c, 5, &rp, sizeof rp);
    gpu_run_kernel(c, 1, 1, 1, 32, 1, 1);
    uint32_t topk = TOPK;
    gpu_select_kernel(c, gg ? gk[l].up_g : K_moe_up_g);
    gpu_bind_buffer(c, 0, &ETAB, eo);
    gpu_bind_buffer(c, 1, &XQ, 0);
    gpu_bind_buffer(c, 2, &MH, 0);
    gpu_copy_bytes(c, 3, &topk, sizeof topk);
    gpu_run_kernel_indirect(c, &INDIRECT, ind_off, 256, 1, 1);
    gpu_select_kernel(c, gg ? gk[l].down_g : K_moe_down_g);
    gpu_bind_buffer(c, 0, &ETAB, eo);
    gpu_bind_buffer(c, 1, &MH, 0);
    gpu_bind_buffer(c, 2, &PARTS, 0);
    gpu_copy_bytes(c, 3, &topk, sizeof topk);
    gpu_run_kernel_indirect(c, &INDIRECT, ind_off + 3 * sizeof(uint32_t), 256,
                            1, 1);
    experts_sum_m(c, b->m, mf_off(b), hs_off(b), TOPK, &MF, &HS);
  }
}

// Credits expert cache usage and updates live routing telemetry after a
// zero-sync resident decode/verify step completes on the GPU.
static void record_fast_stats(const Batch *b) {
  int m = b->m;
  for (int l = 0; l < LAYERS; l++) {
    const int *rt = (const int *)FAST_RT.ptr + (size_t)l * FEW * 16;
    char used[EXPERTS] = {0};
    int need[EXPERTS], nn = 0;
    for (int r = 0; r < m; r++)
      for (int k = 0; k < TOPK; k++) {
        int e = rt[r * 16 + k];
        used[e] = 1;
        expert_stats()->row_own++;
        if (b->row + r < FEW) {
          route_id[b->row + r][l][k] = (uint16_t)e;
          route_from[b->row + r][l][k] = 0;
          route_step[b->row + r][l] = route_steps;
        }
      }
    for (int e = 0; e < EXPERTS; e++)
      if (used[e]) need[nn++] = e;
    expert_stats()->row_unique += nn;
    expert_store_count_use(experts_store, l, need, nn);
  }
}

// m rows at positions pos..: one token, or a token and its drafts.
static void step_rows(GpuCommandBuffer *c, const int *tokens, int m, int pos) {
  for (int i = 0; i < m; i++)
    if (tokens[i] < 0)
      die("an image's token outside a prompt's batch (position %d)", pos + i);
  route_steps++;
  if (!nrows && pos + m > opt.ctx) die("context full (%d tokens)", opt.ctx);
  if (!nrows) state_prepare_write(active, pos, m + 1);
  request_capacity(m);
  double ts = now();
  int64_t rows[FEW][2][ENGRAM_ROWS];
  for (int i = 0; i < m;
       i++) {  // rows of several sequences hash with their own histories
    if (nrows) history = row_state[i]->history;
    engram_hash(tokens[i], nrows ? row_pos[i] : pos + i, rows[i]);
  }
  // The Engram rows are read while the first layers run: the command buffers
  // of layers 1 and 14 run after the experts' of the layer before, which are
  // committed only when the table's rows are in.
  Rows rr = {
      .rows = rows, .n = m, .read = {threads_group_new(), threads_group_new()}};
  rows_begin(&rr);
  for (int e = 0; e < 2; e++) threads_group_enter(rr.read[e]);
  threads_async(NULL, THREADS_INTERACTIVE, &rr, read_rows);
  embed_read(tokens, m, 0, pos);
  phase_s[0] += now() - ts;
  Batch b = {m, pos, 0};
  int ahead = opt.dump_fd < 0;
  int can_fast =
      opt.deepseek.substitute <= 0 && opt.routes_fd < 0 && opt.dump_fd < 0;
  int aged = 0;
  if (can_fast && expert_store_slot_count(experts_store) >= LAYERS * EXPERTS) {
    ts = now();
    expert_store_age_and_resize(experts_store);
    phase_s[5] += now() - ts;
    aged = 1;
    int all_fast = 1;
    uint64_t fast_gen[LAYERS] = {0};
    for (int l = 0; l < LAYERS; l++) {
      step_layer_fast[l] = (uint8_t)expert_store_layer_is_reachable(
          experts_store, l, &fast_gen[l]);
      if (!step_layer_fast[l]) all_fast = 0;
    }
    if (all_fast) {
      double te = now();
      for (int l = 0; l < LAYERS; l++) {
        refresh_layer_addrs(l, fast_gen[l]);
        hold_layer_if_needed(l);
      }
      *c = begin_ds_cmd(m);
      encode_fast_layer(c, &b, 0);
      model_commit(c);
      double tw = now();
      pass_wait_group(rr.read[0]);
      phase_s[0] += now() - tw;
      *c = begin_ds_cmd(m);
      for (int l = 1; l < 14; l++) encode_fast_layer(c, &b, l);
      model_commit(c);
      tw = now();
      pass_wait_group(rr.read[1]);
      phase_s[0] += now() - tw;
      *c = begin_ds_cmd(m);
      for (int l = 14; l < LAYERS; l++) encode_fast_layer(c, &b, l);
      hc_pre_norm(c, m, &HS, 0, &MF, 0, &final_norm);
      head_out(c, m, &logits);
      if (opt.draft && !verifying) draft_encode_step(c, m, pos);
      model_commit(c);
      phase_s[4] += now() - te;
      double ta = now();
      model_sync();
      record_fast_stats(&b);
      held_release();
      phase_s[1] += now() - ta;
      memset(step_layer_fast, 0, sizeof step_layer_fast);
      for (int e = 0; e < 2; e++) threads_group_free(rr.read[e]);
      rows_end(&rr);
      return;
    }
  }
  // The next layer's front is encoded while the current front runs, and
  // joins the queue right after this layer's experts: no gap between them.
  uint64_t sig = layer_front(c, &b, 0), next = 0;
  if (!aged) {
    ts = now();
    expert_store_age_and_resize(
        experts_store);  // no slot is in use between tokens; layer 0's
                         // front uses none
    phase_s[5] += now() - ts;
    if (can_fast && expert_store_mapped_count(experts_store) >= EXPERTS) {
      uint64_t fast_gen = 0;
      for (int l = 1; l < LAYERS; l++)
        step_layer_fast[l] = (uint8_t)expert_store_layer_is_reachable(
            experts_store, l, &fast_gen);
    }
  }
  for (int l = 0; l < LAYERS; l++) {
    GpuCommandBuffer front = ahead && l + 1 < LAYERS
                                 ? front_ahead(&b, l + 1, &next)
                                 : (GpuCommandBuffer){0};
    double t0 = now();
    if (need_residual_pred(
            m, l)) {  // the residual's predictions, signaled before attention
      int keep[FEW * KEEP], first[FEW * AHEAD], nk = 0, nf = 0;
      const int *pc = (const int *)PC.ptr;
      model_wait_signal(sig - 1);
      if (opt.routes_fd < 0) forecast_keep(m, l);
      for (int r = 0; r < m; r++) {
        for (int k = 0; k < KEEP; k++) keep[nk++] = pc[r * PREDICT + k];
        for (int k = 0; k < AHEAD; k++) first[nf++] = pc[r * PREDICT + k];
      }
      read_residual_ahead(l, keep, nk, first, nf, INFLIGHT * m);
    }
    model_wait_signal(
        sig);  // with it, the experts of the layer before have run
    held_release();
    phase_s[1] += now() - t0;
    t0 = now();
    if (opt.routes_fd >= 0 &&
        (write(opt.routes_fd, RT.ptr, TOPK * 4) < 0 ||
         write(opt.routes_fd, PR.ptr, 2 * PREDICT * 4) < 0 ||
         write(opt.routes_fd, PT.ptr, PREDICT * 4) < 0 ||
         write(opt.routes_fd, GL.ptr, EXPERTS * 4) < 0))
      die("routes: write failed");
    routed_rows(c, &b, l, AHEAD, INFLIGHT, opt.deepseek.substitute > 0, ahead);
    if (l == LAYERS - 1) {
      hc_pre_norm(c, m, &HS, 0, &MF, 0, &final_norm);
      head_out(c, m, &logits);
      if (opt.draft && !verifying) draft_encode_step(c, m, pos);
    }
    if (c->buffer) model_commit(c);
    if (l == 0 || l == 13) {  // the next front reads the table's rows
      double tw = now();
      pass_wait_group(rr.read[l == 13]);
      phase_s[0] += now() - tw;
    }
    if (front.buffer) model_commit(&front);
    phase_s[4] += now() - t0;
    if (!ahead) {
      model_sync();  // the streams after attention and after the FFN, then the
                     // routing
      if (opt.dump_fd >= 0 &&
          (write(opt.dump_fd, stream_floats(&H1, 0, HC * DIM), HC * DIM * 4) <
               0 ||
           write(opt.dump_fd, stream_floats(&HS, 0, HC * DIM), HC * DIM * 4) <
               0 ||
           write(opt.dump_fd, RT.ptr, 48) < 0))
        die("dump failed");
      if (l + 1 < LAYERS) next = layer_front(c, &b, l + 1);
    }
    sig = next;
  }
  double ta = now();
  model_sync();
  held_release();
  phase_s[1] += now() - ta;
  memset(step_layer_fast, 0, sizeof step_layer_fast);
  for (int e = 0; e < 2; e++) threads_group_free(rr.read[e]);
  rows_end(&rr);
}

// ---- prefill: many tokens, layer by layer ----

// The prompt's Engram rows are read in the background (see Rows) while the
// GPU works on the layers before; the pass waits for each.

// The statistics of decoded rows (step) and prompt rows (prefill) since
// start, kept apart for the server's view.
ExpertStoreCounts decode_stats, prefill_stats;
uint64_t decode_rows, prefill_rows;
double decode_gpu_s, decode_s;
int prefill_layer, prefill_n;

static void stats_add(ExpertStoreCounts *sum, const ExpertStoreCounts *before) {
  const ExpertStoreCounts *c = expert_stats();
  sum->hits += c->hits - before->hits,
      sum->misses += c->misses - before->misses;
  sum->prefetch_hits += c->prefetch_hits - before->prefetch_hits,
      sum->prefetches += c->prefetches - before->prefetches;
  sum->bytes += c->bytes - before->bytes,
      sum->evictions += c->evictions - before->evictions;
  sum->late += c->late - before->late,
      sum->cancelled += c->cancelled - before->cancelled;
  sum->substituted += c->substituted - before->substituted,
      sum->remaps += c->remaps - before->remaps;
  sum->given_back += c->given_back - before->given_back,
      sum->read_s += c->read_s - before->read_s;
  sum->row_own += c->row_own - before->row_own,
      sum->row_ahead += c->row_ahead - before->row_ahead;
  sum->row_late += c->row_late - before->row_late,
      sum->row_sub += c->row_sub - before->row_sub;
  sum->row_ssd += c->row_ssd - before->row_ssd;
  sum->row_unique += c->row_unique - before->row_unique;
}

static void step(GpuCommandBuffer *c, const int *tokens, int m, int pos) {
  ExpertStoreCounts c0 = *expert_stats();
  double g0 = gpu_times(gpu).busy_seconds, t0 = now();
  step_rows(c, tokens, m, pos);
  stats_add(&decode_stats, &c0);
  decode_rows += m, decode_gpu_s += gpu_times(gpu).busy_seconds - g0,
      decode_s += now() - t0;
}

uint64_t deepseek_dense_bytes(void) {
  return weight_group_resident_bytes(core_weights) +
         weight_group_resident_bytes(vision_weights);
}

uint64_t deepseek_workspace_bytes(void) {
  uint64_t bytes = HS.size + MF.size + SEL.size + CAND.size + IMG.size;
  for (int e = 0; e < 2; e++) bytes += EC[e].size + ES[e].size;
  for (size_t i = 0; i < sizeof work_buffers / sizeof *work_buffers; i++)
    bytes += work_buffers[i]->size;
  return bytes;
}

static int prefix_batch(const Batch *b, int l) {
  return prefix_capture.at > b->pos && prefix_capture.at <= b->pos + b->m &&
         (!prefix_capture.encoder_only || l <= 20);
}

// The capture of the rolling rows at `at` during a prefill from pos, into dst
// (saved_bytes() in save_rows' layout).
static void prefix_prepare(int at, int pos, char *dst) {
  prefix_capture = (PrefixCapture){.at = at};
  if (at < 0) return;
  // Under CED compaction the decoder layers start at ced_first: they hold the
  // whole ring before `at` only if they started a ring or more before it.
  prefix_capture.encoder_only = ced_compact && ced_first + RING > (uint32_t)at;
  prefix_capture.tap_first = at > WINDOW ? at - WINDOW : 0;
  if (prefix_capture.tap_first < pos) prefix_capture.tap_first = pos;
  char *p = dst;
  memset(p, 0, saved_bytes());
  for (int l = 0; l < LAYERS; l++) {
    prefix_capture.ring[l] = p, p += L[l].ring.size;
    if (L[l].kv_source) prefix_capture.cstate[l] = p, p += L[l].cstate.size;
  }
  for (int d = 0; opt.draft && d < DRAFTS; d++) {
    prefix_capture.dring[d] = p, p += D[d].ring.size;
    if (!prefix_capture.encoder_only) {
      if (!prefix_drings[d].obj) prefix_drings[d] = zeros(D[d].ring.size);
      memcpy(prefix_drings[d].ptr, D[d].ring.ptr, D[d].ring.size);
    }
  }
  prefix_capture.history = p;
  if (opt.draft && !prefix_capture.encoder_only && !prefix_taps.obj)
    prefix_taps = zeros((size_t)WINDOW * 3 * DIM * 4);
}

// The previous chunk's attention is already synchronized. Its expert work
// may still run, but that work does not write these attention buffers.
static void prefix_before(const Batch *b, int l) {
  if (!prefix_batch(b, l)) return;
  memcpy(prefix_capture.ring[l], L[l].ring.ptr, L[l].ring.size);
  if (L[l].kv_source)
    memcpy(prefix_capture.cstate[l], L[l].cstate.ptr, L[l].cstate.size);
}

static void prefix_inputs(GpuCommandBuffer *c, const Batch *b, int l) {
  if (prefix_capture.at < 0 || prefix_capture.encoder_only || !opt.draft ||
      l < TARGET)
    return;
  int first =
      b->pos > prefix_capture.tap_first ? b->pos : prefix_capture.tap_first;
  int end =
      b->pos + b->m < prefix_capture.at ? b->pos + b->m : prefix_capture.at;
  if (first >= end) return;
  uint32_t part = l - TARGET;
  gpu_select_kernel(c, K_hc_mean);
  gpu_bind_buffer(c, 0, &HS,
                  (size_t)(b->row + first - b->pos) * HC * DIM * STREAM_BYTES);
  gpu_bind_buffer(c, 1, &prefix_taps,
                  (size_t)(first - prefix_capture.tap_first) * 3 * DIM * 4);
  gpu_copy_bytes(c, 2, &part, sizeof part);
  gpu_run_kernel(c, DIM / 256, end - first, 1, 256, 1, 1);
}

static void prefix_after(const Batch *b, int l) {
  if (!prefix_batch(b, l)) return;
  int first = prefix_capture.at - RING;
  if (first < b->pos) first = b->pos;
  int base = b->pos >= WINDOW - 1 ? b->pos - (WINDOW - 1) : 0;
  for (int p = first; p < prefix_capture.at; p++) {
    const char *src =
        b->m == 1
            ? (const char *)L[l].ring.ptr + (size_t)(p % RING) * HEAD_DIM * 2
            : (const char *)WIN.ptr + (size_t)(p - base) * HEAD_DIM * 2;
    memcpy(prefix_capture.ring[l] + (size_t)(p % RING) * HEAD_DIM * 2, src,
           HEAD_DIM * 2);
  }
  if (L[l].kv_source && L[l].ratio == 2) {
    first = prefix_capture.at - PENDING;
    if (first < b->pos) first = b->pos;
    size_t half = (size_t)PENDING * HEAD_DIM * 4;
    for (int p = first; p < prefix_capture.at; p++) {
      size_t dst = (size_t)(p % PENDING) * HEAD_DIM * 4;
      size_t src = (size_t)(2 + p - b->pos) * HEAD_DIM * 4;
      memcpy(prefix_capture.cstate[l] + dst, CK.ptr + src, HEAD_DIM * 4);
      memcpy(prefix_capture.cstate[l] + half + dst, CS.ptr + src, HEAD_DIM * 4);
    }
  }
  prefix_capture.captured[l] = 1;
}

static void prefix_complete(GpuCommandBuffer *c) {
  if (prefix_capture.at < 0) return;
  for (int l = 0; l < LAYERS; l++)
    if ((!prefix_capture.encoder_only || l <= 20) &&
        !prefix_capture.captured[l])
      die("prefix snapshot missed layer %d", l);
  if (opt.draft && !prefix_capture.encoder_only) {
    Buf original_taps = MAINH, original_rings[DRAFTS];
    MAINH = prefix_taps;
    for (int d = 0; d < DRAFTS; d++)
      original_rings[d] = D[d].ring, D[d].ring = prefix_drings[d];
    prompt_pass = 1;
    draft_keys(c, prefix_capture.at - prefix_capture.tap_first,
               prefix_capture.tap_first);
    prompt_pass = 0;
    for (int d = 0; d < DRAFTS; d++) {
      memcpy(prefix_capture.dring[d], D[d].ring.ptr, D[d].ring.size);
      D[d].ring = original_rings[d];
    }
    MAINH = original_taps;
  }
  forward_info.prefix_tokens = prefix_capture.at;
  forward_info.prefix_encoder_only = prefix_capture.encoder_only;
  prefix_capture.at = -1;
}

// An exact replay at k (deepseek_prefill) rebuilds the rolling rows at k from
// the global rows a state copied: layer l must compute again, from
// replay_first[l], the window keys that its own ring at k and the layer above
// it need. Layer l's keys at a position come from layer l - 1's output there,
// and that output is right only a window (WINDOW - 1 positions) after layer l -
// 1's first row, so each layer below starts a window earlier. The rows a layer
// computes before its outputs are right only give their keys; nothing reads
// their outputs. A ratio-2 compressor starts on a pair.
static int replay_first[LAYERS];

static void replay_starts(int k) {
  int s = k - RING;
  for (int l = LAYERS - 1; l >= 0; l--) {
    if (s > k - RING) s = k - RING;
    if (s < 0) s = 0;
    if (L[l].kv_source && L[l].ratio == 2) s &= ~1;
    replay_first[l] = s;
    s -= WINDOW - 1;
  }
}

int deepseek_rewind_margin(void) { return replay_margin(); }

int deepseek_replay_rows(int k) {
  if (k <= 0) return 0;
  if (opt.deepseek.ced)
    return k < RING ? k : RING;  // a bounded replay: the last ring's positions,
                                 // in every layer
  replay_starts(k);  // deepseek_prefill sets them again for its own replay
  long rows = 0;
  for (int l = 0; l < LAYERS; l++) rows += k - replay_first[l];
  return (int)((rows + LAYERS - 1) / LAYERS);
}

int deepseek_replay_start(int k) {
  if (k <= 0) return 0;
  if (opt.deepseek.ced) return k > RING ? k - RING : 0;
  replay_starts(k);
  return replay_first[0];
}

static int decoder_begin(int n, int pos) {
  if (!ced_compact || ced_first <= (uint32_t)pos) return 0;
  return ced_first - pos < (uint32_t)n ? (int)ced_first - pos : n;
}

static PrefillPrune decoder_plan(int pos, int count, int layer) {
  int remaining = LAYERS - 1 - layer;
  if (remaining < 0) remaining = 0;
  return prefill_prune_plan(pos, count, prefill_prune_end, prefix_capture.at,
                            remaining, WINDOW, replay_margin(), PRUNE_ROWS);
}

// Runs the prompt's rows through every layer. Quitting stops it before its
// next batch of rows: it returns 0, and the state's rows from pos0 on are
// then incomplete. A non-null wait is waited for before each batch's routed
// experts, while the prefill holds none.
static int prefill(GpuCommandBuffer *c, const int *tokens, int n, int pos0,
                   const PassWait *wait) {
  if (pos0 + n > opt.ctx) die("context full (%d tokens)", opt.ctx);
  ced_active = ced_first != 0;
  prompt_pass = 1;
  int retained = n - decoder_begin(n, pos0);
  PrefillPrune plan = {.kept = n, .suffix_rows = n};
  if (prefill_prune_active) {
    plan = decoder_plan(pos0, n, 21);
    retained = decoder_plan(pos0, n, LAYERS - 1).suffix_rows;
  }
  forward_info.chunks++, forward_info.decoder_tokens +=
                         prefill_prune_active ? plan.kept : retained;
  ExpertStoreCounts c0 = *expert_stats();
  prefill_n = n, prefill_layer = 0;
  int write_pos = pos0;
  if ((bounded || replaying) && write_pos < (int)replay_keep)
    write_pos = (int)replay_keep;
  if (pos0 + n > write_pos)
    state_prepare_write(active, write_pos, (pos0 + n + 1) - write_pos);
  request_capacity(n);
  for (int i = 0; i < n; i++) ((uint8_t *)IMG.ptr)[i] = tokens[i] < 0;
  int64_t (*rows)[2][ENGRAM_ROWS] =
      memory_host_alloc_required(work_slot, (size_t)n * sizeof *rows);
  for (int i = 0; i < n; i++) {
    engram_hash(tokens[i], pos0 + i, rows[i]);
    if (prefix_capture.at == pos0 + i + 1)
      memcpy(prefix_capture.history, history, sizeof active->history);
  }
  Rows rr = {
      .rows = rows, .n = n, .read = {threads_group_new(), threads_group_new()}};
  rows_begin(&rr);
  for (int e = 0; e < 2; e++) threads_group_enter(rr.read[e]);
  threads_async(NULL, THREADS_INITIATED, &rr, read_rows);
  if (n >= 256 && opt.deepseek.substitute <=
                      0) {  // a large batch needs nearly every expert: start
                            // reading layer 0's ahead during embedding
    int all[EXPERTS];
    for (int e = 0; e < EXPERTS; e++) all[e] = e;
    expert_store_read_ahead(experts_store, 0, all, EXPERTS, 2 * EXPERTS);
  }
  for (int s = 0; s < n; s += MB)
    embed_rows(c, tokens + s, n - s < MB ? n - s : MB, s, pos0 + s, s + MB < n);
  int stopped = 0;
  for (int l = 0; l < LAYERS && !stopped; l++) {
    if (prefill_prune_active && l > 20) plan = decoder_plan(pos0, n, l);
    expert_store_set_prompt_layer(experts_store, l);
    if (l == 1 || l == 14) pass_wait_group(rr.read[l == 14]);
    int begin = 0, next_rows = n;
    if (ced_compact) {
      int first = decoder_begin(n, pos0);
      if (first && all_logits)
        die("compact prefill cannot return logits for discarded rows");
      // Layer 20 produces full-context global KV; later layers only consume it.
      if (l > 20) begin = first;
      if (l + 1 > 20) next_rows = n - first;
    } else if (prefill_prune_active && l + 1 > 20) {
      next_rows = l + 1 < LAYERS ? decoder_plan(pos0, n, l + 1).kept : 0;
    }
    if (replaying && replay_first[l] - pos0 > begin)
      begin = replay_first[l] - pos0 < n ? replay_first[l] - pos0 : n;
    int first_batch = 1, batch_rows = 0;
    for (int s = begin; s < n; s += batch_rows) {
      if (shutdown_requested()) {
        stopped = 1;
        break;
      }
      int end = n;
      if (prefill_prune_active && l > 20) {
        if (s < plan.prefix_begin) s = plan.prefix_begin;
        if (s >= plan.prefix_end && s < plan.tail_begin) s = plan.tail_begin;
        if (s >= n) break;
        if (s < plan.prefix_end)
          end = plan.prefix_end;  // a batch stays within a kept region
      }
      batch_rows = end - s < MB ? end - s : MB;
      Batch b = {batch_rows, pos0 + s, s};
      if (l > 20) forward_info.decoder_row_layers += b.m;
      prefix_before(&b, l);
      *c = begin_ds_cmd(b.m);
      if (l == 1 || l == 14) engram(c, &b, l);
      capture(c, &b, l, n, retained < WINDOW ? retained : WINDOW);
      prefix_inputs(c, &b, l);
      attention(c, &b, l);
      ffn_front(c, &b, l);
      int overlap_shared = !wait && !other_passes;
      uint64_t sig = overlap_shared ? gpu_signal(c, event) : 0;
      shared_expert(c, b.m, &L[l]);
      model_commit(c);
      if (first_batch)
        expert_store_resize_in_prompt(
            experts_store,
            l);  // layer l - 1's experts may still be in use
      first_batch = 0;
      if (overlap_shared)
        model_wait_signal(sig);
      else
        model_sync();
      held_release();  // the batch before has run
      prefix_after(&b, l);
#ifdef EREMITE_CED_CHECK
      ced_check_routes(l, pos0 + s, b.m, (const int *)RT.ptr);
#endif

      int ahead = opt.deepseek.substitute > 0 ? SUB_KEEP
                  : next_rows > BULK_ROWS     ? EXPERTS
                                              : 8;
      if (prefill_prune_active && !next_rows) ahead = 0;
      if (wait) pass_wait(wait);
      routed_batch(c, &b, l, ahead, 2 * EXPERTS, opt.deepseek.substitute > 0);
      model_commit(c);
    }
    if (stopped) break;
    if (!opt.quiet) fprintf(stderr, "\rprefill: layer %d/%d", l + 1, LAYERS);
    prefill_layer = l + 1;
  }
  expert_store_set_prompt_layer(experts_store, -1);
  prompt_pass = 0;  // the head: one row, as decoding runs it
  if (!opt.quiet) fprintf(stderr, "\r                         \r");
  if (retained && !stopped) {
    *c = gpu_begin(gpu);
    hc_pre_norm(c, 1, &HS, (size_t)(n - 1) * HC * DIM * STREAM_BYTES, &MF,
                (size_t)(n - 1) * MIX * 4, &final_norm);
    head_out(c, 1, &logits);
    model_commit(c);
  }
  model_sync();
  held_release();
  if (all_logits && !stopped) {  // every row's logits, for checks
    for (int r = 0; r < n; r++) {
      *c = gpu_begin(gpu);
      hc_pre_norm(c, 1, &HS, (size_t)r * HC * DIM * STREAM_BYTES, &MF,
                  (size_t)r * MIX * 4, &final_norm);
      head_out(c, 1, &logits);
      model_commit(c);
      model_sync();
      memcpy(all_logits + (size_t)r * VOCAB, logits.ptr, VOCAB * 4);
    }
    memcpy(logits.ptr, all_logits + (size_t)(n - 1) * VOCAB, VOCAB * 4);
  }
  // A stopped prefill may end before layers 1 and 14 waited for the rows:
  // the reader uses rr and rows until it leaves both groups.
  for (int e = 0; e < 2; e++)
    pass_wait_group(rr.read[e]), threads_group_free(rr.read[e]);
  rows_end(&rr);
  memory_host_free(work_slot, rows);
  memset(IMG.ptr, 0, (size_t)n);  // decoding's rows are text
  if (opt.draft && retained && !stopped) {
    int keep = retained < WINDOW ? retained : WINDOW;
    prompt_pass = 1;
    draft_keys(c, keep, pos0 + n - keep);
    prompt_pass = 0;
  }
  expert_store_age_and_resize(experts_store);
  stats_add(&prefill_stats, &c0);
  prefill_rows += n, prefill_layer = prefill_n = 0;
  ced_active = 0;
  return !stopped;
}

// A prefill pass keeps every row's streams, selections and Engram rows
// (about 56 KB plus candidate masks): longer prompts use several passes.
static constexpr int CHUNK = 16384;
static_assert(CHUNK >= MB && CHUNK <= 32768 && CHUNK % MB == 0,
              "bounded prefill chunk with unchanged matrix batches");
static int prefill_chunk = CHUNK;

static uint64_t resizable_bytes(void) {
  uint64_t bytes = 0;
  for (size_t i = 0; i < sizeof work_buffers / sizeof *work_buffers; i++)
    bytes += work_buffers[i]->allocated;
  Buf *request[] = {&HS,    &MF,    &SEL,   &CAND, &IMG,
                    &EC[0], &EC[1], &ES[0], &ES[1]};
  for (size_t i = 0; i < sizeof request / sizeof *request; i++)
    bytes += request[i]->allocated;
  return bytes;
}

// The memory that a pass of rows needs besides its expert cache: the weights,
// the pass's workspace and its host scratch. fixed is the workspace that no
// pass resizes.
static uint64_t pass_memory(int rows, uint64_t fixed) {
  int small =
      replay_margin() + 1 > BATCH_ROWS ? replay_margin() + 1 : BATCH_ROWS;
  int request_rows = rows > small ? rows : small;
  int layer_rows = request_rows < MB ? request_rows : MB;
  uint64_t workspace =
      fixed + request_plan(request_rows, 0) + work_bytes(layer_rows);
  uint64_t host = row_scratch(rows) + (uint64_t)rows * 2 * ENGRAM_ROWS * 8 +
                  (uint64_t)layer_rows * 64;
  return weight_group_required_bytes(core_weights) + workspace + host;
}

// Notes required_bytes: the weights, a full prompt pass's workspace and host
// scratch, and the smallest expert cache for its rows. A load notes it at its
// end, while no pass holds scratch memory in the workspace.
static void note_required_bytes(void) {
  required_bytes =
      pass_memory(prefill_chunk, work_slot->payload - resizable_bytes()) +
      expert_store_pass_minimum_bytes(experts_store, prefill_chunk,
                                      opt.draft ? CACHE_LAYERS : LAYERS);
}

static int prepare_rows(int rows, int prompt) {
  static int previous_rows;
  static uint64_t previous_payload;
  MemorySlot *work = work_slot;
  if (!prompt && work && rows == previous_rows &&
      work->payload == previous_payload)
    return rows;
  if (!work || !core_weights) return rows;
  uint64_t fixed = work->payload - resizable_bytes();
  int candidate = prompt && rows > prefill_chunk ? prefill_chunk : rows;
  for (;;) {
    expert_store_set_pass_rows(experts_store, candidate);
    uint64_t required = pass_memory(candidate, fixed) +
                        expert_store_minimum_bytes(
                            experts_store, opt.draft ? CACHE_LAYERS : LAYERS);
    MemoryAdmission mode =
        candidate > 1 && prompt ? MEMORY_WORKSPACE : MEMORY_REQUIRED;
    if (memory_set_minimum(work->account, required, mode)) {
      previous_rows = prompt ? 0 : rows;
      previous_payload = work->payload;
      return candidate;
    }
    if (!prompt || candidate == 1) return 0;
    candidate = (candidate + 1) / 2;
  }
}

static const float *forward(GpuCommandBuffer *c, const int *tokens, int n,
                            int pos, int prefix_pos, char *prefix_dst,
                            int prompt, const PassWait *wait) {
  if (n < 1 || pos < 0 || n > opt.ctx - pos) die("invalid forward range");
  if (prefix_pos >= 0 && (prefix_pos <= pos || prefix_pos >= pos + n))
    die("invalid prefix snapshot position");
  ced_first = 0, ced_compact = 0, ced_active = 0;
  if (opt.deepseek.ced && n > opt.deepseek.ced + replay_margin())
    ced_first = pos + n - (opt.deepseek.ced + replay_margin()), ced_compact = 1;
#ifdef EREMITE_CED_CHECK
  if (!opt.deepseek.ced)
    ced_first = ced_check_first, ced_compact = ced_check_compact;
#endif
  prefill_prune_active = opt.deepseek.prefill_prune && !ced_first &&
                         !opt.deepseek.ced && !all_logits &&
                         opt.deepseek.substitute <= 0 && opt.dump_fd < 0 &&
                         opt.routes_fd < 0;
  prefill_prune_end = pos + n;
  forward_info = (DeepSeekForwardInfo){
      .tokens = n,
      .ced_tokens = opt.deepseek.ced,
      .ced_applied = ced_compact && ced_first > (uint32_t)pos};
  prefix_prepare(prefix_pos, pos, prefix_dst);
  for (int done = 0, k; done < n; done += k) {
    k = prepare_rows(n - done < prefill_chunk ? n - done : prefill_chunk,
                     prompt || n > 1);
    if (!k) return NULL;
    if ((k > 1 || prompt) && opt.dump_fd < 0) {
      float *every = all_logits;
      if (every) all_logits = every + (size_t)done * VOCAB;
      int completed = prefill(c, tokens + done, k, pos + done, wait);
      all_logits = every;
      if (!completed) {  // quitting stopped it: no logits, and no snapshot of
                         // its rows
        prefix_capture.at = -1, prefill_prune_active = 0;
        return NULL;
      }
    } else {
      for (int i = done; i < done + k; i++) {
        step(c, tokens + i, 1, pos + i);
        forward_info.chunks++, forward_info.decoder_tokens++;
        forward_info.decoder_row_layers += LAYERS - 21;
      }
    }
  }
  prefix_complete(c);
  forward_info.prune_applied =
      prefill_prune_active && forward_info.decoder_tokens < forward_info.tokens;
  prefill_prune_active = 0;
  if (opt.dump_fd >= 0 && write(opt.dump_fd, logits.ptr, VOCAB * 4) < 0)
    die("dump failed");
  return (const float *)logits.ptr;
}

const float *deepseek_forward(const int *tokens, int n, int pos) {
  GpuCommandBuffer cmd = {0};
  return forward(&cmd, tokens, n, pos, -1, 0, 0, NULL);
}

const float *deepseek_prefill(const int *tokens, int n, int from, int replay,
                              int capture, Snapshot **captured,
                              const PassWait *wait) {
  GpuCommandBuffer cmd = {0};
  if (from < 0 || from >= n || n > opt.ctx)
    die("invalid prefill of positions %d to %d", from, n);
  if (!from) replay = 0;
  int start = from;
  if (replay && opt.deepseek.ced) {  // the bounded replay: the ring's positions
                                     // before from, windows cut off there
    start = deepseek_replay_start(from);
    bounded = 1, bounded_first = (uint32_t)start, replay_keep = (uint32_t)from;
  } else if (replay) {
    replay_starts(from), start = replay_first[0], replaying = 1,
                         replay_keep = (uint32_t)from;
  }
  if (capture >= 0 && (capture <= start || capture >= n || !captured))
    die("invalid capture at %d in a prefill of positions %d to %d", capture,
        start, n);
  // The capture also keeps, with --prefill-prune, the decoder rows before it
  // that its window needs.
  Snapshot *x = 0;
  if (capture >= 0) {
    x = xmalloc(sizeof *x);
    *x = (Snapshot){.pos = capture,
                    .extent = LAYERS - 1,
                    .rows =
                        memory_host_alloc_required(&state_slot, saved_bytes())};
  }
  deepseek_continue_at(tokens, start);
  const float *lg = forward(&cmd, tokens + start, n - start, start, capture,
                            x ? x->rows : 0, 1, wait);
  replaying = 0, bounded = 0;
  if (x && !lg)
    deepseek_snapshot_free(x),
        x = 0;  // a prefill that did not finish has no capture
  if (x) {
    if (forward_info.prefix_encoder_only) x->extent = 20;
    *captured = x;
  }
  return lg;
}

DeepSeekForwardInfo deepseek_last_forward_info(void) { return forward_info; }

// ---- the vision encoder (inference/vision.py ViT and Aligner) ----

typedef struct {
  Buf norm1, norm2, b_qkv, b_o;
  Lin qkv, o, w1, w2;
} VitBlock;

static struct {
  int loaded;
  // patch: proj with its 588 inputs zero-padded to VIT_K.
  Lin patch, a1, a2;
  Buf patch_b, norm, a1_b, a2_b;
  VitBlock b[32];
} vit;

static const Media *imgs;  // the prompt's images (deepseek_set_prefill_images)
static int nimgs;

// The vision encoder's weights (0.97 GB) load at the first image.
static void vit_prepare(void) {
  if (vit.loaded) return;
  vision_weights =
      weight_group_new(gpu, work_slot->account, "DeepSeek vision weights");
  weight_group = vision_weights;
  char s[96];
  Tensor t = tensor_index_get(checkpoint, "vision.patch_embed.proj.weight");
  vit.patch = (Lin){.n = 1024, .k = VIT_K};
  weight_group_add_padded(vision_weights, &vit.patch.w, t, VIT_K);
  vec(&vit.patch_b,
      tensor_index_get(checkpoint, "vision.patch_embed.proj.bias"));
  for (int l = 0; l < 32; l++) {
    VitBlock *b = &vit.b[l];
    snprintf(s, sizeof s, "vision.blocks.%d.attn.wqkv", l), lin(&b->qkv, s);
    snprintf(s, sizeof s, "vision.blocks.%d.attn.wo", l), lin(&b->o, s);
    snprintf(s, sizeof s, "vision.blocks.%d.mlp.w1", l), lin(&b->w1, s);
    snprintf(s, sizeof s, "vision.blocks.%d.mlp.w2", l), lin(&b->w2, s);
    vec(&b->b_qkv,
        tensor_index_get(checkpoint, "vision.blocks.%d.attn.wqkv.bias", l)),
        vec(&b->b_o,
            tensor_index_get(checkpoint, "vision.blocks.%d.attn.wo.bias", l));
    vec(&b->norm1,
        tensor_index_get(checkpoint, "vision.blocks.%d.norm1.weight", l)),
        vec(&b->norm2,
            tensor_index_get(checkpoint, "vision.blocks.%d.norm2.weight", l));
  }
  vec(&vit.norm, tensor_index_get(checkpoint, "vision.norm.weight"));
  lin(&vit.a1, "aligner.w1"),
      vec(&vit.a1_b, tensor_index_get(checkpoint, "aligner.w1.bias"));
  lin(&vit.a2, "aligner.w2"),
      vec(&vit.a2_b, tensor_index_get(checkpoint, "aligner.w2.bias"));
  vit.loaded = 1;
  weight_group = core_weights;
}

// y = x W^T for m rows, then bf(y + bias), or rounded to BF16 without a bias.
static void vit_linear(GpuCommandBuffer *c, const Lin *w, int m, const Buf *x,
                       uint32_t lda, const Buf *y, const Buf *bias) {
  uint32_t n = (uint32_t)w->n;
  linear(c, w, m, x, 0, lda, y, 0, n, !bias);
  if (!bias) return;
  gpu_select_kernel(c, K_vit_bias);
  gpu_bind_buffer(c, 0, y, 0), gpu_bind_buffer(c, 1, bias, 0),
      gpu_copy_bytes(c, 2, &n, 4);
  gpu_run_kernel(c, n / 256, m, 1, 256, 1, 1);
}

static void vit_norm(GpuCommandBuffer *c, const Buf *x, const Buf *w,
                     const Buf *y, int m) {
  gpu_select_kernel(c, K_vit_norm);
  gpu_bind_buffer(c, 0, x, 0), gpu_bind_buffer(c, 1, w, 0),
      gpu_bind_buffer(c, 2, y, 0);
  gpu_run_kernel(c, m, 1, 1, 256, 1, 1);
}

static void vit_add(GpuCommandBuffer *c, const Buf *x, const Buf *y, int m) {
  gpu_select_kernel(c, K_vit_add);
  gpu_bind_buffer(c, 0, x, 0), gpu_bind_buffer(c, 1, y, 0);
  gpu_run_kernel(c, m * 1024 / 256, 1, 1, 256, 1, 1);
}

static float bf_cpu(float f) {  // round to BF16, ties to even
  uint32_t u;
  memcpy(&u, &f, 4);
  u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
  memcpy(&f, &u, 4);
  return f;
}

// The Aligner's GELU (exact, erf), on the CPU in double precision, rounded
// to float as the reference computes it, then to BF16.
static void vit_gelu_row(void *ctx, size_t r) {
  float *g = (float *)ctx + r * DIM;
  for (int i = 0; i < DIM; i++)
    g[i] = bf_cpu((float)(0.5 * g[i] * (1 + erf(g[i] / sqrt(2.0)))));
}

int deepseek_encode_image(Media *im) {
  GpuCommandBuffer cmd = {0};
  if (im->rows) return 1;
  vit_prepare();
  uint32_t n = (uint32_t)(im->vh * im->vw), L = (uint32_t)(im->th * im->tw);
  uint32_t np = (n + 63) / 64 * 64,
           dims[2] = {n,
                      np};  // vit_attn's rows: the patches, padded to its tiles
  MemorySlot *work = work_slot, *weights = weight_group_slot(vision_weights);
  uint64_t old_layer = 0;
  for (size_t i = 0; i < sizeof work_buffers / sizeof *work_buffers; i++)
    old_layer += work_buffers[i]->allocated;
  size_t sizes[] = {
      (size_t)n * VIT_K * 4, (size_t)n * 64 * 4,   (size_t)n * 1024 * 4,
      (size_t)n * 1024 * 4,  (size_t)n * 1024 * 4, (size_t)n * 3072 * 4,
      (size_t)np * 3072 * 2, (size_t)n * 5632 * 4, (size_t)n * 2816 * 4,
      (size_t)L * 9216 * 4,  (size_t)L * DIM * 4,  (size_t)L * DIM * 4};
  uint64_t temporary = (size_t)L * DIM * 2;
  for (size_t i = 0; i < sizeof sizes / sizeof *sizes; i++)
    temporary += gpu_round_up_to_pages(sizes[i]);
  MemorySlot *entries[] = {work, weights};
  uint64_t bytes[] = {work->payload - old_layer + work_bytes(MB) + temporary,
                      weight_group_required_bytes(vision_weights)};
  if (!memory_admit(entries, bytes, 2, MEMORY_REQUIRED)) return 0;
  memory_pin(weights, 1);
  work_capacity(MB);
  weight_group_load(vision_weights);
  im->rows = memory_host_alloc_required(work_slot, (size_t)L * DIM * 2);
  im->memory = work_slot;
  Buf px = resident_alloc((size_t)n * VIT_K * 4),
      cs = resident_alloc((size_t)n * 64 * 4);
  for (size_t i = 0; i < (size_t)n * VIT_K; i++)
    ((uint32_t *)px.ptr)[i] = (uint32_t)im->patch[i] << 16;
  image_rope(im, (float *)cs.ptr);
  Buf y = resident_alloc((size_t)n * 1024 * 4),
      x = resident_alloc((size_t)n * 1024 * 4),
      t = resident_alloc((size_t)n * 1024 * 4);
  Buf qkv = resident_alloc((size_t)n * 3072 * 4),
      hv = resident_alloc((size_t)np * 3072 * 2);
  Buf h = resident_alloc((size_t)n * 5632 * 4),
      a = resident_alloc((size_t)n * 2816 * 4);
  Buf u = resident_alloc((size_t)L * 9216 * 4),
      g = resident_alloc((size_t)L * DIM * 4),
      f = resident_alloc((size_t)L * DIM * 4);
  cmd = gpu_begin(gpu);
  vit_linear(&cmd, &vit.patch, n, &px, VIT_K, &x, &vit.patch_b);
  model_commit(&cmd);
  for (int l = 0; l < 32; l++) {  // a command buffer per block: one long buffer
                                  // would hold up the display
    VitBlock *b = &vit.b[l];
    cmd = gpu_begin(gpu);
    vit_norm(&cmd, &x, &b->norm1, &y, n);
    vit_linear(&cmd, &b->qkv, n, &y, 1024, &qkv, &b->b_qkv);
    gpu_select_kernel(&cmd, K_vit_rope);
    gpu_bind_buffer(&cmd, 0, &qkv, 0), gpu_bind_buffer(&cmd, 1, &cs, 0);
    gpu_run_kernel(&cmd, 1024 / 256, n, 1, 256, 1, 1);
    gpu_select_kernel(&cmd, K_vit_heads);
    gpu_bind_buffer(&cmd, 0, &qkv, 0), gpu_bind_buffer(&cmd, 1, &hv, 0),
        gpu_copy_bytes(&cmd, 2, dims, sizeof dims);
    gpu_run_kernel(&cmd, 768 / 256, np, 1, 256, 1, 1);
    gpu_select_kernel(&cmd, K_vit_attn);
    gpu_bind_buffer(&cmd, 0, &hv, 0), gpu_bind_buffer(&cmd, 1, &y, 0),
        gpu_copy_bytes(&cmd, 2, dims, sizeof dims);
    gpu_run_kernel(&cmd, np / 64, 16, 1, 128, 1, 1);
    vit_linear(&cmd, &b->o, n, &y, 1024, &t, &b->b_o);
    vit_add(&cmd, &x, &t, n);
    vit_norm(&cmd, &x, &b->norm2, &y, n);
    vit_linear(&cmd, &b->w1, n, &y, 1024, &h, 0);
    gpu_select_kernel(&cmd, K_vit_swiglu);
    gpu_bind_buffer(&cmd, 0, &h, 0), gpu_bind_buffer(&cmd, 1, &a, 0);
    gpu_run_kernel(&cmd, 2816 / 256, n, 1, 256, 1, 1);
    vit_linear(&cmd, &b->w2, n, &a, 2816, &t, 0);
    vit_add(&cmd, &x, &t, n);
    model_commit(&cmd);
  }
  uint32_t gr[3] = {(uint32_t)im->vh, (uint32_t)im->vw, (uint32_t)im->tw};
  cmd = gpu_begin(gpu);
  vit_norm(&cmd, &x, &vit.norm, &y, n);
  gpu_select_kernel(&cmd, K_vit_unfold);
  gpu_bind_buffer(&cmd, 0, &y, 0), gpu_bind_buffer(&cmd, 1, &u, 0),
      gpu_copy_bytes(&cmd, 2, gr, sizeof gr);
  gpu_run_kernel(&cmd, 9216 / 256, L, 1, 256, 1, 1);
  vit_linear(&cmd, &vit.a1, L, &u, 9216, &g, &vit.a1_b);
  model_commit(&cmd);
  model_sync();
  threads_apply(L, THREADS_INITIATED, g.ptr, vit_gelu_row);
  cmd = gpu_begin(gpu);
  vit_linear(&cmd, &vit.a2, L, &g, DIM, &f, &vit.a2_b);
  model_commit(&cmd);
  model_sync();
  for (size_t i = 0; i < (size_t)L * DIM; i++)
    im->rows[i] = (uint16_t)(((uint32_t *)f.ptr)[i] >> 16);
  Buf *all[] = {&px, &cs, &x, &y, &t, &qkv, &hv, &h, &a, &u, &g, &f};
  for (size_t i = 0; i < sizeof all / sizeof *all; i++) gpu_free(all[i]);
  memory_pin(weights, 0);
  return 1;
}

void deepseek_set_prefill_images(const Media *im, int n) {
  imgs = im, nimgs = n;
}

// The embedding of prompt position pos inside an image span
// (merge_image_embeddings): the delimiters' learned rows, or the image's
// feature rows in reading order.
static const uint16_t *image_row(int pos) {
  for (int i = 0; i < nimgs; i++) {
    const Media *im = &imgs[i];
    int j = pos - im->start, n = media_span_length(im);
    if (j < 0 || j >= n) continue;
    if (j == 0)
      return (const uint16_t *)(image_markers[0].ptr + image_markers[0].off);
    if (j == n - 1)
      return (const uint16_t *)(image_markers[1].ptr + image_markers[1].off);
    int r = (j - 1) / (im->tw + 1), c = (j - 1) % (im->tw + 1);
    if (c == im->tw)
      return (const uint16_t *)(image_markers[2].ptr + image_markers[2].off);
    if (!im->rows) die("the image at position %d was not encoded", im->start);
    return im->rows + ((size_t)r * im->tw + c) * DIM;
  }
  die("position %d: an image's token outside the prompt's images", pos);
}

// ---- the DSpark draft (inference/model.py forward_spec) ----

// One stage with m query/output rows and all BLOCK key/value rows at pos...
// Each query attends to the stage's window (the main model's keys through
// pos - 1) and every drafted row's key. Only the final stage may trim m.
static void draft_stage(GpuCommandBuffer *c, int d, int pos) {
  const int m = BLOCK;  // the token's row and the noise tokens'
  Layer *y = &D[d];
  hc_mix(c, BLOCK, &DHS, 0, y, 0, &MA, 0, &DMF, 0, 0);
  products(c, 2,
           (Prod[]){{&y->wq_a, &QA, 0, QRANK}, {&y->wkv, &KV, 0, HEAD_DIM}}, m,
           &XQ, 0, DIM, 1);
  uint32_t n = QRANK;
  gpu_select_kernel(c, K_rmsnorm);
  gpu_bind_buffer(c, 0, &QA, 0), gpu_bind_buffer(c, 1, &y->q_norm, 0),
      gpu_bind_buffer(c, 2, &QR, 0), gpu_bind_buffer(c, 3, &QRQ, 0),
      gpu_copy_bytes(c, 4, &n, 4);
  gpu_run_kernel(c, m, 1, 1, 1024, 1, 1);
  linear(c, &y->wq_b, m, &QRQ, 0, QRANK, &Q, 0, HEADS * HEAD_DIM, 1);
  Win bw = {(uint32_t)pos, (uint32_t)pos, 1u << 30};
  gpu_select_kernel(c, K_kv_window);
  gpu_bind_buffer(c, 0, &KV, 0), gpu_bind_buffer(c, 1, &y->kv_norm, 0),
      gpu_bind_buffer(c, 2, &cs_base, 0), gpu_bind_buffer(c, 3, &BLK, 0),
      gpu_copy_bytes(c, 4, &bw, sizeof bw);
  gpu_run_kernel(c, BLOCK, 1, 1, 512, 1, 1);
  Att at = {{(uint32_t)pos - 1, 0, WINDOW},
            0,
            1,
            0,
            0,
            0,
            0};  // the draft's BF16 rows
  AttTarget *tgt = (AttTarget *)ATGT.ptr + (size_t)(LAYERS + d) * FEW;
  for (int r = 0; r < m; r++) {
    size_t qr = (size_t)r * HEADS * HEAD_DIM * 4;
    tgt[r] = (AttTarget){.q = Q.address + qr,
                         .ring = y->ring.address,
                         .comp = BLK.address,
                         .sel = DSEL.address,
                         .cs = cs_base.address + (size_t)(r + 1) * 32 * 8,
                         .o = O.address + qr,
                         .at = at};
  }
  attend_batch(c, LAYERS + d, m, &y->sink);
  uint32_t p32 = pos;
  gpu_select_kernel(c, K_attn_out);
  gpu_bind_buffer(c, 0, &O, 0), gpu_bind_buffer(c, 1, &cs_base, 0),
      gpu_bind_buffer(c, 2, &O, 0), gpu_copy_bytes(c, 3, &p32, 4);
  gpu_run_kernel(c, m * HEADS * HEAD_DIM / 256, 1, 1, 256, 1, 1);
  linear(c, &y->wo_a, m, &O, 0, HEADS * HEAD_DIM, &OA, 0, OGROUPS * ORANK, 1);
  quant(c, &OA, &OA, (size_t)m * OGROUPS * ORANK);
  linear_hc_post(c, &y->wo_b, m, &OA, 0, OGROUPS * ORANK, &MA, &DHS, 0, &H1);
  hc_mix(c, m, &H1, 0, y, 1, &DMF, 0, &MA, 0, 0);
  linear(c, &y->gate, m, &X, 0, DIM, &GL, 0, DRAFT_EXPERTS, 0);
  route_top(c, m, &(Routing){&GL, 0, y, &RT, 0, DRAFT_TOPK, 16, 1}, 1, 0);
  shared_expert(c, m, y);
  size_t eo = (size_t)(2 * LAYERS + d) * ETAB_STRIDE;
  uint64_t stage_gen = 0;
  if (opt.deepseek.substitute <= 0 &&
      expert_store_layer_is_reachable(experts_store, LAYERS + d, &stage_gen)) {
    refresh_layer_addrs(LAYERS + d, stage_gen);
    hold_layer_if_needed(LAYERS + d);
    size_t addr_off = (size_t)(LAYERS + d) * EXPERTS * sizeof(LayerExpertAddr);
    size_t ind_off = (size_t)(LAYERS + d) * 6 * sizeof(uint32_t);
    ResolveParams rp = {
        (uint32_t)m, DRAFT_TOPK, DRAFT_EXPERTS, INTER / 32, DIM / 32, 0u, 1u};
    gpu_select_kernel(c, K_resolve_expert_groups);
    gpu_bind_buffer(c, 0, &RT, 0);
    gpu_bind_buffer(c, 1, &LAYER_ADDRS, addr_off);
    gpu_bind_buffer(c, 2, &ETAB, eo);
    gpu_bind_buffer(c, 3, &INDIRECT, ind_off);
    gpu_bind_buffer(c, 4, &FAST_RT, 0);
    gpu_copy_bytes(c, 5, &rp, sizeof rp);
    gpu_run_kernel(c, 1, 1, 1, 32, 1, 1);
    uint32_t topk = DRAFT_TOPK;
    gpu_select_kernel(c, K_moe_up_g);
    gpu_bind_buffer(c, 0, &ETAB, eo);
    gpu_bind_buffer(c, 1, &XQ, 0);
    gpu_bind_buffer(c, 2, &MH, 0);
    gpu_copy_bytes(c, 3, &topk, sizeof topk);
    gpu_run_kernel_indirect(c, &INDIRECT, ind_off, 256, 1, 1);
    gpu_select_kernel(c, K_moe_down_g);
    gpu_bind_buffer(c, 0, &ETAB, eo);
    gpu_bind_buffer(c, 1, &MH, 0);
    gpu_bind_buffer(c, 2, &PARTS, 0);
    gpu_copy_bytes(c, 3, &topk, sizeof topk);
    gpu_run_kernel_indirect(c, &INDIRECT, ind_off + 3 * sizeof(uint32_t), 256,
                            1, 1);
    experts_sum_m(c, m, 0, 0, DRAFT_TOPK, &DMF, &DHS);
    return;
  }
  model_commit(c);
  model_sync();
  int need[BLOCK * DRAFT_TOPK], nn = 0;
  int *rt = (int *)RT.ptr;
  float *rw = (float *)RT.ptr;
  for (int r = 0; r < m; r++) {
    if (opt.deepseek.substitute > 0)
      expert_stats()->substituted += substitute(
          LAYERS + d, &D[d], (const float *)GL.ptr + (size_t)r * DRAFT_EXPERTS,
          DRAFT_EXPERTS, rt + r * 16, rw + r * 16 + 8, DRAFT_TOPK, 0, 0);
    for (int k = 0; k < DRAFT_TOPK; k++) {
      int e = rt[r * 16 + k], i = 0;
      while (i < nn && need[i] != e) i++;
      if (i == nn) need[nn++] = e;
    }
  }
  expert_store_read_and_wait(experts_store, LAYERS + d, need, nn);
  *c = gpu_begin(gpu);
  int ng =
      build_expert_groups(c, LAYERS + d, eo, m, DRAFT_TOPK, rt, rw, NULL, 0);
  experts_go_grouped(c, LAYERS + d, eo, ng, DRAFT_TOPK);
  experts_sum_m(c, m, 0, 0, DRAFT_TOPK, &DMF, &DHS);
}

// The rows are the token at pos and the noise token; after the stages, each
// row's logits plus the Markov head's bias for the token before it (the
// token, then the previous draft) give the next draft, on the GPU. Every
// stage computes all BLOCK rows, whose keys every query sees; the head and
// bias use the first n rows, whose drafts are wanted.
void deepseek_propose_drafts(int token, int pos, int *drafts, int n) {
  GpuCommandBuffer cmd = {0};
  if (token < 0) die("a draft after an image's token (position %d)", pos);
  if (n < 1 || n > BLOCK)
    die("deepseek_propose_drafts needs 1 to %d draft rows", BLOCK);
  work_capacity(BLOCK);
  double t0 = now();
  int64_t t = token;
  io_read_rows(embed_t.fd, embed_t.off, DIM * 2, &t, 1, DEROW.ptr);
  for (int r = 0; r < BLOCK; r++) {  // the first stage collapses the identical
                                     // streams with (1, 0, 0, 0)
    float *pre = (float *)DMF.ptr + r * MIX;
    pre[0] = 1, pre[1] = pre[2] = pre[3] = 0;
  }
  ((int *)DTOK.ptr)[0] = token;
  cmd = gpu_begin(gpu);
  gpu_select_kernel(&cmd, K_embed);
  gpu_bind_buffer(&cmd, 0, &DEROW, 0), gpu_bind_buffer(&cmd, 1, &DHS, 0);
  gpu_run_kernel(&cmd, DIM / 256, BLOCK, 1, 256, 1, 1);
  for (int d = 0; d < DRAFTS; d++) draft_stage(&cmd, d, pos);
  hc_pre_norm(&cmd, n, &DHS, 0, &DMF, 0, &draft_norm);
  head_out(&cmd, n, &DLOG);
  uint32_t v = VOCAB;
  for (int r = 0; r < n; r++) {
    gpu_select_kernel(&cmd, K_markov);
    gpu_bind_buffer(&cmd, 0, &markov_embed, 0),
        gpu_bind_buffer(&cmd, 1, &markov_head, 0),
        gpu_bind_buffer(&cmd, 2, &DTOK, r * 4);
    gpu_bind_buffer(&cmd, 3, &DLOG, (size_t)r * VOCAB * 4);
    gpu_run_kernel(&cmd, VOCAB / 8, 1, 1, 256, 1, 1);
    gpu_select_kernel(&cmd, K_argmax);
    gpu_bind_buffer(&cmd, 0, &DLOG, (size_t)r * VOCAB * 4),
        gpu_bind_buffer(&cmd, 1, &DTOK, (r + 1) * 4),
        gpu_copy_bytes(&cmd, 2, &v, 4);
    gpu_run_kernel(&cmd, 1, 1, 1, 1024, 1, 1);
  }
  model_commit(&cmd), model_sync();
  held_release();
  memcpy(drafts, (int *)DTOK.ptr + 1, n * sizeof *drafts);
  phase_s[6] += now() - t0;
}

// A pass of the token at pos and its drafts. Rows after the accepted ones
// leave nothing later positions read (see RING and PENDING), except the
// Engram history, which deepseek_accept rebuilds, and the draft's windows,
// which it writes for the accepted rows only.
static int32_t verify_history[3];

const float *deepseek_verify(const int *tokens, int m, int pos) {
  GpuCommandBuffer cmd = {0};
  if (m < 1 || m > replay_margin() + 1 || m > FEW)
    die("invalid target verification row count");
  memcpy(verify_history, history, sizeof active->history);
  verifying = 1;
  step(&cmd, tokens, m, pos);
  verifying = 0;
  return (const float *)logits.ptr;
}

void deepseek_accept(const int *tokens, int n, int pos) {
  GpuCommandBuffer cmd = {0};
  memcpy(history, verify_history, sizeof active->history);
  for (int i = 0; i < n; i++)
    history[2] = history[1], history[1] = history[0],
    history[0] = ngram.map[tokens[i]];
  if (opt.draft) {
    verifying = 1;
    draft_keys(&cmd, n, pos);
    verifying = 0;
  }
}

// Clears the request's state: window rings, compressed rows, compressor
// rows and the Engram history. A state that grew shrinks back to page 0.
void deepseek_zero_state(void) {
  model_sync();
  if (!kv_page_table_reset_writable(&active->kv, 1))
    die("out of memory resetting attention state");
  memset(active->kv.pages[0]->buf.ptr, 0, active->kv.layout.page_bytes);
  for (int d = 0; opt.draft && d < DRAFTS; d++)
    memset(D[d].ring.ptr, 0, D[d].ring.size);
  for (int l = 0; l < LAYERS; l++) {
    memset(L[l].ring.ptr, 0, L[l].ring.size);
    if (L[l].kv_source) memset(L[l].cstate.ptr, 0, L[l].cstate.size);
  }
  memset(history, 0, sizeof active->history);
}

// ---- kernel bandwidth on the model's own matrices ----

static int descending(const void *a, const void *b) {
  float x = *(const float *)a, y = *(const float *)b;
  return (x < y) - (x > y);
}

// One matrix per layer, so that no cache holds them; the best of three
// rounds after a warm-up round.
static double timed(void (*f)(GpuCommandBuffer *c, int r), int reps) {
  GpuCommandBuffer cmd = {0};
  double best = 1e9;
  for (int round = 0; round < 4; round++) {
    double g = gpu_times(gpu).busy_seconds;
    cmd = gpu_begin(gpu);
    for (int r = 0; r < reps; r++) f(&cmd, r);
    model_commit(&cmd);
    model_sync();
    if (round && gpu_times(gpu).busy_seconds - g < best)
      best = gpu_times(gpu).busy_seconds - g;
  }
  return best / reps;
}

static size_t bench_field;
static const Buf *bench_in;
static int bench_m;

static void bench_mv(GpuCommandBuffer *c, int r) {
  Lin *w = (Lin *)((char *)&L[r % LAYERS] + bench_field);
  linear(c, w, 1, bench_in, 0, w->k, &AO, 0, w->n, 1);
}

static void bench_mm(GpuCommandBuffer *c, int r) {
  Lin *w = (Lin *)((char *)&L[r % LAYERS] + bench_field);
  linear(c, w, bench_m, bench_in, 0, w->k, &Q, 0, w->n, 1);
}

static void bench_head(GpuCommandBuffer *c, int r) {
  (void)r, head_out(c, 1, &logits);
}

static void bench_experts(GpuCommandBuffer *c, int r) {
  int idx[TOPK] = {0, 1, 2, 3, 4, 5};
  float wts[TOPK] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
  memcpy(RT.ptr, idx, sizeof idx), memcpy(RT.ptr + 32, wts, sizeof wts);
  model_commit(c);  // routed_rows opens its own command buffer, which the
                    // benchmark commits
  held_release();
  routed_rows(c, &(Batch){1, 0, 0}, r % 8, AHEAD, INFLIGHT, 0, 0);
}

static void bench_hc(GpuCommandBuffer *c, int r) {
  (void)r, hc_mix(c, 1, &HS, 0, &L[5], 0, &MA, 0, &MF, 0, 0);
}

static void bench_attend(GpuCommandBuffer *c, int r) {
  (void)r;
  Att at = {{1000, 0, RING},
            0,
            1,
            opt.deepseek.packed_state_rows != 0,
            L[2].comp_off,
            L[2].kv_page_shift,
            0};
  attend_one(c, &Q, 0, &L[5].ring, &active->kv.gpu_addrs, &SEL, 0, &L[5].sink,
             &cs_comp, 0, &O, 0, &at);
}

void deepseek_run_bench(void) {
  GpuCommandBuffer cmd = {0};
  work_capacity(MB);
#define OFF(f) offsetof(Layer, f)

  struct {
    const char *name;
    size_t field;
    const Buf *in;
  } mats[] = {{"wq_a  1280x5120 fp8", OFF(wq_a), &XQ},
              {"wq_b  32768x1280 fp8", OFF(wq_b), &QRQ},
              {"wkv   512x5120 fp8", OFF(wkv), &XQ},
              {"wo_a  8192x4096 fp8", OFF(wo_a), &O},
              {"wo_b  5120x8192 fp8", OFF(wo_b), &OA},
              {"sh1   2304x5120 fp8", OFF(sh1), &XQ},
              {"sh2   5120x2304 fp8", OFF(sh2), &SHH},
              {"gate  384x5120 bf16", OFF(gate), &X}};

  for (size_t i = 0; i < sizeof mats / sizeof *mats; i++) {
    Lin *w = (Lin *)((char *)&L[0] + mats[i].field);
    bench_field = mats[i].field, bench_in = mats[i].in, bench_m = 1024;
    double tm = timed(bench_mm, LAYERS);  // first, so that its milliseconds of
                                          // work raise the clock for one row's
    double t = timed(bench_mv, LAYERS),
           bytes = (double)w->n * w->k * (w->s.obj ? 1 : 2);
    fprintf(stderr,
            "%-24s %8.1f us %7.1f GB/s | 1024 rows %8.1f us %6.1f TFLOPS\n",
            mats[i].name, t * 1e6, bytes / t / 1e9, tm * 1e6,
            2.0 * 1024 * w->n * w->k / tm / 1e12);
  }
  {  // products of 4 rows at once (verify passes) against each row alone, and
     // their time
    const Lin *ws[] = {&L[3].wo_a, &L[3].wq_b, &L[3].gate};
    const char *names[] = {"wo_a (grouped fp8)", "wq_b (fp8)", "gate (bf16)"};
    for (int i = 0; i < 3; i++) {
      const Lin *w = ws[i];
      float *in = (float *)SC.ptr;
      for (size_t j = 0; j < 4 * (size_t)w->k; j++)
        in[j] = (float)((j * 2654435761u) % 2001) / 1000.0f - 1.0f;
      cmd = gpu_begin(gpu);
      for (int r = 0; r < 4; r++)
        linear(&cmd, w, 1, &SC, (size_t)r * w->k * 4, w->k, &O,
               (size_t)r * w->n * 4, w->n, 1);
      linear(&cmd, w, 4, &SC, 0, w->k, &Q, 0, w->n, 1);
      model_commit(&cmd);
      model_sync();
      int diff = memcmp(O.ptr, Q.ptr, (size_t)4 * w->n * 4) != 0;
      bench_field = (size_t)((const char *)w - (const char *)&L[3]),
      bench_in = &SC;
      double t1 = timed(bench_mv, LAYERS), tm[3];
      for (int j = 0; j < 3; j++)
        bench_m = 2 << j, tm[j] = timed(bench_mm, LAYERS) / t1;
      fprintf(stderr,
              "%-24s 4 rows at once %s each row alone; 2, 4, 8 rows take %.2f, "
              "%.2f, %.2f x one row's time\n",
              names[i], diff ? "DIFFER from" : "equal", tm[0], tm[1], tm[2]);
    }
  }
  bench_field = OFF(wq_a), bench_in = &XQ;
  double t = timed(bench_head, 4);
  fprintf(stderr, "%-24s %8.1f us %7.1f GB/s\n",
          head_q6.obj ? "head  129280x5120 q6_k" : "head  129280x5120 bf16",
          t * 1e6, 129280.0 * 5120 * (head_q6.obj ? 210.0 / 256 : 2) / t / 1e9);
  int idx[TOPK] = {0, 1, 2, 3, 4, 5};
  for (int l = 0; l < 8; l++)
    expert_store_read_and_wait(experts_store, l, idx,
                               TOPK);  // 48 distinct experts

  t = timed(bench_experts, 40);
  double ebytes =
      0;  // one expert's bytes as stored, averaged over layers 0 to 7
  for (int l = 0; l < 8; l++)
    for (int k = 0; k < expert_spans[l]; k++)
      ebytes += expert_span[l][0][k].len / 8.0;
  fprintf(stderr, "%-24s %8.1f us %7.1f GB/s\n", "6 routed experts", t * 1e6,
          6.0 * ebytes / t / 1e9);
  double t0 = now();  // CPU-GPU round trip: a tiny command buffer signals, the
                      // CPU sees it
  for (int r = 0; r < 200; r++) {
    cmd = gpu_begin(gpu);
    quant(&cmd, &X, &XQ, DIM);
    uint64_t v = gpu_signal(&cmd, event);
    model_commit(&cmd);
    model_wait_signal(v);
  }
  model_sync();
  fprintf(stderr, "%-24s %8.1f us\n", "signal round trip",
          (now() - t0) / 200 * 1e6);
  {  // the top 512 of 3000 index scores, against a CPU selection; distinct,
     // then tied scores
    for (int tied = 0; tied < 2; tied++) {
      const int n = 3000;
      float *sc = (float *)SC.ptr;
      for (int i = 0; i < n; i++)
        sc[i] = tied ? (float)((i * 7919) % 13)
                     : (float)((i * 2654435761u) % 100003) - 50000;
      Index ix = {n - 1, 1, (uint32_t)opt.ctx, 0, 0, 0, 0};
      cmd = gpu_begin(gpu);
      gpu_select_kernel(&cmd, K_index_topk);
      gpu_bind_buffer(&cmd, 0, &SC, 0), gpu_bind_buffer(&cmd, 1, &SEL, 0),
          gpu_copy_bytes(&cmd, 2, &ix, sizeof ix),
          gpu_bind_buffer(&cmd, 3, &CAND, 0);
      gpu_run_kernel(&cmd, 1, 1, 1, 1024, 1, 1);
      model_commit(&cmd);
      model_sync();
      const int *sel = (const int *)SEL.ptr;
      float kth;  // the 512th largest score
      float *sorted = xmalloc(n * 4);
      memcpy(sorted, sc, n * 4);
      for (int i = 0; i < 512; i++)
        for (int j = i + 1; j < n; j++)
          if (sorted[j] > sorted[i]) {
            float t = sorted[i];
            sorted[i] = sorted[j];
            sorted[j] = t;
          }
      kth = sorted[511];
      int above = 0, ok = sel[0] == 512;
      for (int i = 0; i < n; i++) above += sc[i] > kth;
      for (int k = 0, at_kth = 0; k < 512 && ok; k++) {
        int p = sel[1 + k];
        ok = p >= 0 && p < n && (k == 0 || p > sel[k]) && sc[p] >= kth;
        at_kth += sc[p] == kth;
        if (k == 511) ok = ok && at_kth == 512 - above;
      }
      fprintf(stderr, "index_topk of 3000 %s scores: %s\n",
              tied ? "tied" : "distinct", ok ? "matches" : "MISMATCH");
      free(sorted);
    }
  }
  {  // layer 20's candidate blocks of 40,000 scores, and the top 512 within
     // them, against a CPU selection
    const int n = 40000, nb = (n + 7) / 8;
    float *sc = (float *)SC.ptr, *best = xmalloc(nb * 4),
          *sorted = xmalloc(n * 4);
    for (int i = 0; i < n; i++)
      sc[i] = (float)((i * 2654435761u) % 100003) - 50000;
    Index ix = {n - 1, 1, n, (nb + 31) / 32, 0, 0, 0};
    cmd = gpu_begin(gpu);
    gpu_select_kernel(&cmd, K_cand_topk);
    gpu_bind_buffer(&cmd, 0, &SC, 0), gpu_bind_buffer(&cmd, 1, &CAND, 0),
        gpu_copy_bytes(&cmd, 2, &ix, sizeof ix);
    gpu_run_kernel(&cmd, 1, 1, 1, 1024, 1, 1);
    gpu_select_kernel(&cmd, K_index_topk);
    gpu_bind_buffer(&cmd, 0, &SC, 0), gpu_bind_buffer(&cmd, 1, &SEL, 0),
        gpu_copy_bytes(&cmd, 2, &ix, sizeof ix),
        gpu_bind_buffer(&cmd, 3, &CAND, 0);
    gpu_run_kernel(&cmd, 1, 1, 1, 1024, 1, 1);
    model_commit(&cmd);
    model_sync();
    for (int b = 0; b < nb;
         b++) {  // a block's best score; the newest block always in
      best[b] = b == nb - 1 ? INFINITY : sc[b * 8];
      for (int i = b * 8 + 1; b < nb - 1 && i < b * 8 + 8; i++)
        best[b] = fmaxf(best[b], sc[i]);
    }
    memcpy(sorted, best, nb * 4);
    qsort(sorted, nb, 4, descending);
    const uint32_t *bits = (const uint32_t *)CAND.ptr;
    float kth = sorted[CAND_TOP - 1];  // the 2048th best block
    int kept = 0, ok = 1, m = 0;
    for (int b = 0; b < nb; b++) {
      int in = bits[b / 32] >> (b % 32) & 1;
      ok &= in == (best[b] >= kth), kept += in;
      for (int i = b * 8; in && i < b * 8 + 8 && i < n; i++)
        sorted[m++] = sc[i];  // the candidates' scores
    }
    qsort(sorted, m, 4, descending);
    const int *sel = (const int *)SEL.ptr;
    int good = sel[0] == 512, above = 0;
    for (int b = 0; b < nb; b++)
      for (int i = b * 8;
           (bits[b / 32] >> (b % 32) & 1) && i < b * 8 + 8 && i < n; i++)
        above += sc[i] > sorted[511];
    for (int k = 0, at = 0; k < 512 && good; k++) {
      int p = sel[1 + k];
      good = p >= 0 && p < n && (k == 0 || p > sel[k]) &&
             (bits[p / 256] >> (p / 8 % 32) & 1) && sc[p] >= sorted[511];
      at += sc[p] == sorted[511];
      if (k == 511) good = good && at == 512 - above;
    }
    fprintf(stderr,
            "cand_topk of %d blocks: %d kept, %s; index_topk within them: %s\n",
            nb, kept, ok && kept == CAND_TOP ? "matches" : "MISMATCH",
            good ? "matches" : "MISMATCH");
    free(best), free(sorted);
  }
  // the same work after idle gaps, as decoding waits for the SSD between
  // layers, and after a gap in which gpu_keep_clock_up spins
  for (int mode = 0; mode < 3; mode++) {
    int gap = mode ? 3 : 0;
    double busy = 0;
    for (int r = 0; r < 40; r++) {
      if (mode == 2) keep_clock(2.8e-3);
      double a = now();
      while (now() - a < gap * 1e-3) {}
      double g = gpu_times(gpu).busy_seconds;
      cmd = gpu_begin(gpu);
      for (int k = 0; k < 6; k++) bench_mv(&cmd, r * 6 + k);
      model_commit(&cmd);
      model_sync();
      busy += gpu_times(gpu).busy_seconds - g;
    }
    fprintf(stderr, "6 x wq_a after %d ms %s %8.1f us\n", gap,
            mode == 2 ? "kept busy" : "idle     ", busy / 40 * 1e6);
  }

  state_prepare_write(active, 0, 1025);
  ((int *)SEL.ptr)[0] = 512;
  for (int i = 0; i < 512; i++) ((int *)SEL.ptr)[1 + i] = i;

  struct {
    const char *name;
    void (*f)(GpuCommandBuffer *c, int r);
  } small[] = {{"hc mix, split, pre-norm", bench_hc},
               {"attention (&cmd, 640 rows)", bench_attend}};

  for (size_t i = 0; i < sizeof small / sizeof *small; i++)
    fprintf(stderr, "%-24s %8.1f us\n", small[i].name,
            timed(small[i].f, 40) * 1e6);
}

// ---- the attention state of several sequences ----

// active: deepseek_load's state, or the one deepseek_set_state_in_use chose
static int
    taken;  // deepseek_load's state went to a caller of deepseek_state_new
static size_t state_rings[LAYERS], state_compressors[LAYERS],
    state_drafts[DRAFTS];
// Total byte size of one packed 256-token KV page across all KV sources.
static size_t kv_page_bytes;

// Returns log2(n) for positive power-of-two n.
static uint32_t log2_pow2(int n) {
  uint32_t s = 0;
  for (int v = n; v > 1; v >>= 1) s++;
  return s;
}

// Allocation layout belongs to the loaded model, not to whichever state
// happens to be bound. Eviction can leave the bindings empty.
static void remember_state_layout(void) {
  size_t off = 0;
  for (int l = 0; l < LAYERS; l++) {
    state_rings[l] = L[l].ring.size;
    state_compressors[l] = L[l].kv_source ? L[l].cstate.size : 0;
    if (!L[l].kv_source) continue;
    int prows = DS_KV_PAGE_TOKENS / L[l].ratio;
    L[l].kv_page_rows = (uint32_t)prows;
    L[l].kv_page_shift = log2_pow2(prows);
    L[l].comp_off = off;
    off += (size_t)prows * (size_t)comp_row_bytes();
  }
  for (int l = 0; l < LAYERS; l++) {
    if (!L[l].kv_source) continue;
    L[l].key_off = off;
    off += (size_t)L[l].kv_page_rows * (size_t)key_row_bytes();
  }
  kv_page_bytes = off;
  for (int d = 0; d < DRAFTS; d++)
    state_drafts[d] = opt.draft ? D[d].ring.size : 0;
}

// Metal page backend wrappers so host unit tests can intercept GPU calls.
static Buf ds_kv_alloc(void *ctx, MemorySlot *slot, size_t bytes) {
  Buf b = gpu_try_alloc_required((Gpu *)ctx, slot, bytes);
  if (b.obj) gpu_set_resident(&b, 1);
  return b;
}

static void ds_kv_release(void *ctx, Buf *buf) {
  (void)ctx;
  if (buf->obj) gpu_mark_to_free(buf);
}

static void ds_kv_commit(void *ctx) { gpu_commit_residency((Gpu *)ctx); }

static size_t ds_kv_round(size_t bytes) { return gpu_round_up_to_pages(bytes); }

// Returns the KV page allocation backend backed by state_slot.
static KvPageBackend ds_kv_backend(void) {
  return (KvPageBackend){
      .ctx = gpu,
      .slot = &state_slot,
      .alloc = ds_kv_alloc,
      .release = ds_kv_release,
      .commit = ds_kv_commit,
      .round_bytes = ds_kv_round,
  };
}

// Returns the packed 256-token KV page layout for all KV sources.
static KvPageLayout ds_kv_layout(void) {
  int max_pages = (opt.ctx + 1 + DS_KV_PAGE_TOKENS - 1) / DS_KV_PAGE_TOKENS;
  StateGrowthPolicy table_growth = {
      .start_cap = KV_TABLE_START_PAGES,
      .factor = 2,
      .max_step = KV_TABLE_MAX_GROW_PAGES,
      .align = KV_TABLE_ALIGN_PAGES,
      .max_cap = max_pages,
  };
  return kv_page_layout_init_packed(DS_KV_PAGE_TOKENS, kv_page_bytes,
                                    table_growth);
}

// Ensures KV pages covering `[pos, pos + count)` are allocated and privately
// owned (copy-on-write on shared pages), zeroing newly appended pages so guard
// rows are deterministic and syncing the GPU only when needed.
static void state_prepare_write(State *s, int pos, int count) {
  if (count <= 0) return;
  if (pos < 0 || pos + count > opt.ctx + 1)
    die("context full (%d tokens)", opt.ctx);
  if (!kv_page_table_needs_sync(&s->kv, pos, count)) return;
  model_sync();
  int old_npages = s->kv.npages;
  if (!kv_page_table_prepare_write(&s->kv, pos, count))
    die("out of memory growing KV cache to %d tokens", pos + count - 1);
  for (int p = old_npages; p < s->kv.npages; p++)
    memset(s->kv.pages[p]->buf.ptr, 0, s->kv.layout.page_bytes);
}

// The rows later positions overwrite: every window ring, the compressor
// rows and the Engram history.
static size_t saved_bytes(void) {
  size_t n = sizeof active->history;
  for (int l = 0; l < LAYERS; l++) n += state_rings[l] + state_compressors[l];
  for (int d = 0; opt.draft && d < DRAFTS; d++) n += state_drafts[d];
  return n;
}

// The proportional bytes a state owns once it holds `positions` (s null: a new
// state): its rolling buffers, its paged compressed rows and index keys
// (including the guard row at `positions`), and any rewind copy.
size_t deepseek_state_bytes(const State *s, int positions) {
  KvPageLayout layout = ds_kv_layout();
  KvPageBackend backend = ds_kv_backend();
  size_t n = saved_bytes() - sizeof active->history +
             (s && s->saved ? saved_bytes() : 0);
  return n + kv_page_table_bytes(s ? &s->kv : NULL, &backend, &layout,
                                 positions + 1);
}

// Returns the extra bytes allocated when copying `positions` tokens from `src`
// into a new state that grows to `target_positions`.
size_t deepseek_state_copy_bytes(const State *src, int positions,
                                 int target_positions) {
  size_t rolling = saved_bytes() - sizeof active->history;
  return rolling + kv_page_table_fork_delta_bytes(&src->kv, positions,
                                                  target_positions + 1);
}

static void base_state(void) {  // deepseek_load's buffers as the state in use
  remember_state_layout();
  active = xmalloc(sizeof *active);
  *active = (State){0};
  history = active->history;
  for (int l = 0; l < LAYERS; l++) {
    active->ring[l] = L[l].ring;
    if (L[l].kv_source) active->cstate[l] = L[l].cstate;
  }
  for (int d = 0; opt.draft && d < DRAFTS; d++) active->dring[d] = D[d].ring;
  KvPageLayout layout = ds_kv_layout();
  kv_page_table_init(&active->kv, ds_kv_backend(), &layout);
  if (!kv_page_table_prepare_write(&active->kv, 0, 1))
    die("out of memory allocating initial KV page");
  memset(active->kv.pages[0]->buf.ptr, 0, active->kv.layout.page_bytes);
  bound = active;
}

// Allocates a state's zeroed buffer of bytes. Returns whether it fits.
static int state_buffer(Buf *b, size_t bytes) {
  *b = gpu_try_alloc_required(gpu, &state_slot, bytes);
  if (!b->obj) return 0;
  gpu_set_resident(b, 1);
  gpu_commit_residency(gpu);
  memset(b->ptr, 0, bytes);
  return 1;
}

State *deepseek_state_new(void) {
  if (!taken) return taken = 1, active;
  State *s = xmalloc(sizeof *s);
  *s = (State){0};
  KvPageLayout layout = ds_kv_layout();
  kv_page_table_init(&s->kv, ds_kv_backend(), &layout);
  int fits = kv_page_table_prepare_write(&s->kv, 0, 1);
  if (fits) memset(s->kv.pages[0]->buf.ptr, 0, s->kv.layout.page_bytes);
  for (int l = 0; fits && l < LAYERS; l++) {
    fits = state_buffer(&s->ring[l], state_rings[l]);
    if (fits && L[l].kv_source)
      fits = state_buffer(&s->cstate[l], state_compressors[l]);
  }
  for (int d = 0; fits && opt.draft && d < DRAFTS; d++)
    fits = state_buffer(&s->dring[d], state_drafts[d]);
  if (!fits) {
    deepseek_state_free(s);
    return NULL;
  }
  return s;
}

void deepseek_state_free(State *s) {
  if (s == active) die("the attention state in use cannot be freed");
  kv_page_table_free(&s->kv);
  for (int l = 0; l < LAYERS; l++) {
    gpu_free(&s->ring[l]);
    if (L[l].kv_source) gpu_free(&s->cstate[l]);
  }
  for (int d = 0; opt.draft && d < DRAFTS; d++) gpu_free(&s->dring[d]);
  memory_host_free(&state_slot, s->saved);
  free(s);
}

static void bind(const State *s) {  // the layers' state buffers: s's, for the
                                    // dispatches encoded next
  bound = s;
  for (int l = 0; l < LAYERS; l++) {
    L[l].ring = s->ring[l];
    if (L[l].kv_source) L[l].cstate = s->cstate[l];
  }
  for (int d = 0; opt.draft && d < DRAFTS; d++) D[d].ring = s->dring[d];
}

void deepseek_set_state_in_use(State *s) {
  model_sync();
  bind(s);
  history = s->history;
  active = s;
}

const float *deepseek_decode_rows(State **st, const int *tokens, const int *pos,
                                  int m) {
  GpuCommandBuffer cmd = {0};
  if (m < 1 || m > BATCH_ROWS)
    die("%d rows of sequences at once: 1 to %d", m, BATCH_ROWS);
  for (int r = 0; r < m; r++) {
    if (pos[r] >= opt.ctx) die("context full (%d tokens)", opt.ctx);
    state_prepare_write(st[r], pos[r], 2);
    row_state[r] = st[r], row_pos[r] = pos[r];
  }
  nrows = m;
  step(&cmd, tokens, m, pos[0]);
  nrows = 0;
  history = active->history;
  return (const float *)logits.ptr;
}

static void save_rows(int restore) {
  model_sync();
  if (!active->saved) {
    if (restore) die("no saved attention state");
    active->saved = memory_host_alloc_required(&state_slot, saved_bytes());
  }
  char *p = active->saved;
#define ROWS(b)                                                                \
  (restore ? memcpy((b).ptr, p, (b).size) : memcpy(p, (b).ptr, (b).size),      \
   p += (b).size)
  for (int l = 0; l < LAYERS; l++) {
    ROWS(L[l].ring);
    if (L[l].kv_source) ROWS(L[l].cstate);
  }
  for (int d = 0; opt.draft && d < DRAFTS; d++) ROWS(D[d].ring);
#undef ROWS
  if (restore)
    memcpy(history, p, sizeof active->history);
  else
    memcpy(p, history, sizeof active->history);
}

void deepseek_save_rewind_point(void) { save_rows(0); }

void deepseek_restore_rewind_point(void) { save_rows(1); }

// ---- snapshots and row copies, for the server's KV prefix cache ----

// s's rolling rows to p, or (restore) p's to s.
static void rolling(State *s, char *p, int restore) {
#define ROLL(b)                                                                \
  (restore ? memcpy((b).ptr, p, (b).size) : memcpy(p, (b).ptr, (b).size),      \
   p += (b).size)
  for (int l = 0; l < LAYERS; l++) {
    ROLL(s->ring[l]);
    if (L[l].kv_source) ROLL(s->cstate[l]);
  }
  for (int d = 0; opt.draft && d < DRAFTS; d++) ROLL(s->dring[d]);
#undef ROLL
  int32_t *h = s->history;
  if (restore)
    memcpy(h, p, sizeof active->history);
  else
    memcpy(p, h, sizeof active->history);
}

Snapshot *deepseek_snapshot_take(State *s, int pos, const float *lg) {
  model_sync();
  Snapshot *x = xmalloc(sizeof *x);
  *x = (Snapshot){.pos = pos,
                  .extent = LAYERS - 1,
                  .rows =
                      memory_host_alloc_required(&state_slot, saved_bytes())};
  rolling(s, x->rows, 0);
  if (lg)
    x->logits = memory_host_alloc_required(&state_slot, VOCAB * 4),
    memcpy(x->logits, lg, VOCAB * 4);
  return x;
}

void deepseek_snapshot_restore(State *s, const Snapshot *x) {
  if (x->extent != LAYERS - 1)
    die("an encoder-only snapshot cannot restore a whole state");
  model_sync();
  rolling(s, x->rows, 1);
}

void deepseek_snapshot_free(Snapshot *x) {
  if (x)
    memory_host_free(&state_slot, x->rows),
        memory_host_free(&state_slot, x->logits), free(x);
}

size_t deepseek_snapshot_bytes(int with_logits) {
  return saved_bytes() + (with_logits ? VOCAB * 4 : 0);
}

int deepseek_snapshot_pos(const Snapshot *x) { return x->pos; }

int deepseek_snapshot_extent(const Snapshot *x) { return x->extent; }

const float *deepseek_snapshot_logits(const Snapshot *x) { return x->logits; }

// The paged KV regions of each KV source (compressed rows and index keys).
// Global rows never change before a state's position; the guard row at
// `positions / ratio` is computed again where a state continues. When fill is
// nonzero and keep is 0, resets s to hold privately owned pages for `positions`
// + guard; when keep > 0, preserves shared CoW pages before `keep` and makes
// `[keep, positions]` writable.
static int state_regions(State *s, int keep, int positions, int fill,
                         StateRegion *out) {
  int cap_tokens = s->kv.npages * DS_KV_PAGE_TOKENS;
  if (positions < 0 || keep < 0 || keep > positions ||
      (!fill && positions >= cap_tokens))
    die("invalid rows of %d..%d positions", keep, positions);
  model_sync();
  if (fill) {
    if (keep == 0) {
      if (!kv_page_table_reset_writable(&s->kv, positions + 1))
        die("out of memory sizing state to %d positions", positions);
    } else {
      if (keep >= cap_tokens)
        die("kept prefix %d exceeds state pages %d", keep, cap_tokens);
      int old_npages = s->kv.npages;
      if (!kv_page_table_prepare_write(&s->kv, keep, positions + 1 - keep))
        die("out of memory extending state from %d to %d positions", keep,
            positions);
      for (int p = old_npages; p < s->kv.npages; p++)
        memset(s->kv.pages[p]->buf.ptr, 0, s->kv.layout.page_bytes);
    }
    memory_host_free(&state_slot, s->saved),
        s->saved = NULL;  // its rewind point belonged to its old rows
  }
  int n = 0;
  for (int l = 0; l < LAYERS; l++) {
    if (!L[l].kv_source) continue;
    out[n++] = (StateRegion){.data = s->kv.host_ptrs,
                             .unit = (uint32_t)comp_row_bytes(),
                             .ratio = (uint32_t)L[l].ratio,
                             .guard = 1,
                             .lag = 0,
                             .page_rows = L[l].kv_page_rows,
                             .page_offset = L[l].comp_off};
    out[n++] = (StateRegion){.data = s->kv.host_ptrs,
                             .unit = (uint32_t)key_row_bytes(),
                             .ratio = (uint32_t)L[l].ratio,
                             .guard = 1,
                             .lag = 0,
                             .page_rows = L[l].kv_page_rows,
                             .page_offset = L[l].key_off};
  }
  return n;
}

void deepseek_state_copy(State *dst, const State *src, int positions) {
  if (dst == active || dst == src)
    die("the attention state in use cannot be overwritten");
  int src_cap = src->kv.npages * DS_KV_PAGE_TOKENS;
  if (positions < 0 || positions >= src_cap)
    die("invalid state copy of %d positions", positions);
  model_sync();
  if (!kv_page_table_fork(&dst->kv, &src->kv, positions + 1))
    die("out of memory forking KV cache at %d positions", positions);
  memory_host_free(&state_slot, dst->saved);
  dst->saved = NULL;
}

// A snapshot's rows block and logits, or a state's rolling rows in the
// block's order (rolling()), as at pos.
static int snapshot_parts(Snapshot *x, State *s, int pos, SnapshotPart *out,
                          int32_t *meta, int *nmeta) {
  model_sync();
  int n = 0;
  *nmeta = 2;
  if (x) {
    meta[0] = x->pos, meta[1] = x->extent;
    out[n++] = (SnapshotPart){x->rows, saved_bytes()};
    if (x->logits) out[n++] = (SnapshotPart){x->logits, VOCAB * 4};
    return n;
  }
  meta[0] = pos, meta[1] = LAYERS - 1;
  for (int l = 0; l < LAYERS; l++) {
    out[n++] = (SnapshotPart){s->ring[l].ptr, s->ring[l].size};
    if (L[l].kv_source)
      out[n++] = (SnapshotPart){s->cstate[l].ptr, s->cstate[l].size};
  }
  for (int d = 0; opt.draft && d < DRAFTS; d++)
    out[n++] = (SnapshotPart){s->dring[d].ptr, s->dring[d].size};
  out[n++] = (SnapshotPart){s->history, sizeof s->history};
  return n;
}

static Snapshot *snapshot_alloc(const int32_t *meta, int nmeta,
                                int with_logits) {
  if (nmeta != 2 || meta[1] != LAYERS - 1) return NULL;  // a whole state's only
  Snapshot *x = xmalloc(sizeof *x);
  *x = (Snapshot){.pos = meta[0],
                  .extent = meta[1],
                  .rows =
                      memory_host_alloc_required(&state_slot, saved_bytes())};
  if (with_logits)
    x->logits = memory_host_alloc_required(&state_slot, VOCAB * 4);
  return x;
}

void deepseek_continue_at(const int *tokens, int pos) {
  for (int s = 0; s < 3; s++) {
    int t = pos > s ? tokens[pos - 1 - s] : 0;
    history[s] =
        t < 0 ? -1 : ngram.map[t];  // an image position: dead (see engram_hash)
  }
}

// ---- the model interface (model.h) ----

static int end_token = -1;  // config.json's eos_token_id

static int ds_load(Gpu *model_gpu, MemorySlot *work, const char *dir,
                   const Options *o) {
  char path[1024];
  snprintf(path, sizeof path, "%s/config.json", dir);
  char *text = read_file(path, 0);
  const Json *eos = json_get(json_parse(text), "eos_token_id");
  if (!eos || eos->type != J_NUM) die("%s: no eos_token_id", path);
  end_token = (int)eos->num;
  free(text);
  return deepseek_load(model_gpu, work, dir, o);
}

// The state the layers work on: s, bound when it is not already.
static void use(ModelState *s) {
  if ((State *)s != active) deepseek_set_state_in_use((State *)s);
}

// Before a state in use is freed or overwritten: the layers bind an empty
// state, which nothing runs on until the next use binds a real one.
static State parked;

static void park(const ModelState *s) {
  if ((const State *)s == active) deepseek_set_state_in_use(&parked);
}

static int ds_vocab(void) { return VOCAB; }

static int ds_max_rows(void) { return BATCH_ROWS; }

static int ds_max_verify(void) { return VERIFY_DRAFTS + 1; }

static int ds_draft_block(void) { return opt.draft; }

static int ds_rewind(void) { return deepseek_rewind_margin(); }

static int ds_stop(int token) { return token == end_token; }

static ModelState *ds_state_new(void) {
  return (ModelState *)deepseek_state_new();
}

static void ds_state_free(ModelState *s) {
  park(s);
  deepseek_state_free((State *)s);
}

static size_t ds_state_bytes(const ModelState *s, int positions) {
  return deepseek_state_bytes((const State *)s, positions);
}

static size_t ds_state_copy_bytes(const ModelState *src, int positions,
                                  int target_positions) {
  return deepseek_state_copy_bytes((const State *)src, positions,
                                   target_positions);
}

static void ds_state_copy(ModelState *dst, const ModelState *src,
                          int positions) {
  park(dst);
  deepseek_state_copy((State *)dst, (const State *)src, positions);
}

static ModelSnapshot *ds_snapshot_take(ModelState *s, int pos,
                                       const float *lg) {
  return (ModelSnapshot *)deepseek_snapshot_take((State *)s, pos, lg);
}

static void ds_snapshot_restore(ModelState *s, const ModelSnapshot *x) {
  deepseek_snapshot_restore((State *)s, (const Snapshot *)x);
}

static void ds_snapshot_free(ModelSnapshot *x) {
  deepseek_snapshot_free((Snapshot *)x);
}

static size_t ds_snapshot_bytes(int with_logits) {
  return deepseek_snapshot_bytes(with_logits);
}

static const float *ds_snapshot_logits(const ModelSnapshot *x) {
  return deepseek_snapshot_logits((const Snapshot *)x);
}

static int ds_state_regions(ModelState *s, int keep, int positions, int fill,
                            StateRegion *out) {
  if (fill) park(s);
  return state_regions((State *)s, keep, positions, fill, out);
}

static int ds_snapshot_parts(ModelSnapshot *x, ModelState *s, int pos,
                             SnapshotPart *out, int32_t *meta, int *nmeta) {
  return snapshot_parts((Snapshot *)x, (State *)s, pos, out, meta, nmeta);
}

static ModelSnapshot *ds_snapshot_alloc(const int32_t *meta, int nmeta,
                                        int with_logits) {
  return (ModelSnapshot *)snapshot_alloc(meta, nmeta, with_logits);
}

static const float *ds_prefill(ModelState *s, const int *tokens, int n,
                               int from, int replay, int capture,
                               ModelSnapshot **captured, float *every,
                               const PassWait *wait) {
  use(s);
  if (every && replay && from) die("every position's logits of a replay");
  Snapshot *x = 0;
  all_logits = every;
  const float *lg = deepseek_prefill(tokens, n, from, replay, capture,
                                     captured ? &x : 0, wait);
  all_logits = 0;
  // a capture of layers 0-20 only (under CED compaction) restores no whole
  // state
  if (x && deepseek_snapshot_extent(x) != LAYERS - 1)
    deepseek_snapshot_free(x), x = 0;
  if (captured) *captured = (ModelSnapshot *)x;
  return lg;
}

static const float *ds_rows(ModelState *const *states, const int *tokens,
                            const int *pos, int m) {
  use(states[0]);  // the layers are bound to a real state while the rows bind
                   // their own
  if (m > 1 && !prepare_rows(m, 0)) return NULL;
  if (m == 1) {  // one state's token: the decoding path with its read-aheads
    return deepseek_forward(tokens, 1, pos[0]);
  }
  return deepseek_decode_rows((State **)states, tokens, pos, m);
}

static const double *ds_draft(ModelState *s, int token, int pos, int *drafts,
                              int n, Sampler *sampler) {
  (void)sampler;
  use(s);
  deepseek_propose_drafts(token, pos, drafts, n);
  return NULL;
}

static const float *ds_verify(ModelState *s, const int *tokens, int m,
                              int pos) {
  if (!prepare_rows(m, 0)) return NULL;
  use(s);
  return deepseek_verify(tokens, m, pos);
}

static void ds_accept(ModelState *s, const int *tokens, int n, int pos) {
  use(s);
  deepseek_accept(tokens, n, pos);
}

static void ds_seek(ModelState *s, const int *tokens, int pos) {
  use(s);
  deepseek_continue_at(tokens, pos);
}

static MemorySlot *ds_weight_slot(void) {
  return core_weights ? weight_group_slot(core_weights) : NULL;
}

static void ds_counters(ModelCounters *c) {
  *c = (ModelCounters){.decode_rows = decode_rows,
                       .prefill_rows = prefill_rows,
                       .decode_seconds = decode_s,
                       .decode_gpu_seconds = decode_gpu_s,
                       .prefill_layer = prefill_layer,
                       .prefill_rows_now = prefill_n,
                       .layers = LAYERS,
                       .experts_per_row = LAYERS * TOPK,
                       .routed_layers = LAYERS,
                       .experts_per_layer = EXPERTS,
                       .dense_bytes =
                           weight_group_resident_bytes(core_weights) +
                           weight_group_resident_bytes(vision_weights),
                       .decode = decode_stats,
                       .prefill = prefill_stats};
  c->experts = LAYERS * EXPERTS;
  if (!experts_store) return;  // registered, never loaded
  c->cache = *expert_stats();
  c->cache_bytes = expert_store_bytes(experts_store);
  c->slot_bytes = expert_store_slot_bytes(experts_store);
  c->cache_slots = expert_store_slot_count(experts_store);
  c->mapped = expert_store_mapped_count(experts_store);
  c->cap = expert_store_slot_limit(experts_store);
  c->max_slots = expert_store_slot_maximum(experts_store);
  c->uncached_bytes =
      expert_store_bytes_without_slot(experts_store, &c->uncached);
  c->required_bytes = required_bytes;
}

// Before the first load there is no store: nothing to mark or count.
static void ds_active(int active) {
  if (experts_store) expert_store_set_request_running(experts_store, active);
}

static uint64_t ds_cache_bytes(void) {
  return experts_store ? expert_store_bytes(experts_store) : 0;
}

static void ds_plan(ModelPlan *p) {
  DeepSeekForwardInfo f = deepseek_last_forward_info();
  *p = (ModelPlan){.chunks = f.chunks,
                   .tokens = f.tokens,
                   .decoder_tokens = f.decoder_tokens,
                   .ced_applied = f.ced_applied,
                   .prune_applied = f.prune_applied,
                   .prefix_tokens = f.prefix_tokens};
}

static int ds_idle(void) {
  expert_store_resize_when_idle(experts_store);
  return expert_store_slot_count(experts_store);
}

// A CLI generation's report: the prompt's plan after its prefill, and per
// decoded token the expert selections, the workspace, and where decoding's
// time went.
static void ds_report(FILE *out, int at, int tokens) {
  static uint64_t rows0, unique0, workspace;
  static double phase0[7], gap0;
  if (at == 0) {
    DeepSeekForwardInfo f = deepseek_last_forward_info();
    fprintf(out,
            "{\"prefill_prune\":{\"applied\":%s,\"tokens\":%d,\"decoder_"
            "tokens\":%d,\"decoder_row_layers\":%d,"
            "\"chunks\":%d,\"prefix_tokens\":%d}}\n",
            f.prune_applied ? "true" : "false", f.tokens, f.decoder_tokens,
            f.decoder_row_layers, f.chunks, f.prefix_tokens);
    rows0 = decode_rows, unique0 = expert_stats()->row_unique,
    workspace = deepseek_workspace_bytes();
    memcpy(phase0, phase_s, sizeof phase0);
    gap0 = gpu_times(gpu).idle_seconds;
    return;
  }
  uint64_t computed = decode_rows - rows0;
  fprintf(out,
          "{\"decode_experts\":{\"computed_rows\":%llu,\"selected\":%llu,"
          "\"unique_layer_requests\":%llu}}\n",
          (unsigned long long)computed,
          (unsigned long long)(computed * LAYERS * TOPK),
          (unsigned long long)(expert_stats()->row_unique - unique0));
  fprintf(out,
          "{\"workspace\":{\"resizable_after_prefill_bytes\":%llu,\"resizable_"
          "after_decode_bytes\":%llu}}\n",
          (unsigned long long)workspace,
          (unsigned long long)deepseek_workspace_bytes());
  double per = tokens ? 1e3 / tokens : 0;
  fprintf(out,
          "decode per token (ms): rows %.1f, waits %.1f, loads %.1f, prefetch "
          "%.1f, encode %.1f, adapt %.1f, "
          "drafting %.1f; GPU idle between command buffers %.1f\n",
          (phase_s[0] - phase0[0]) * per, (phase_s[1] - phase0[1]) * per,
          (phase_s[2] - phase0[2]) * per, (phase_s[3] - phase0[3]) * per,
          (phase_s[4] - phase0[4]) * per, (phase_s[5] - phase0[5]) * per,
          (phase_s[6] - phase0[6]) * per,
          (gpu_times(gpu).idle_seconds - gap0) * per);
}

static void ds_chat(char *text, size_t cap, const char *prompt, int images,
                    int think) {
  char user[16 * 32 + 1] = "";
  for (int i = 0; i < images && i < 16; i++)
    strcat(user, MEDIA_MARK "\n\n");  // each image's place, then the text
  if (think)
    snprintf(text, cap,
             "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: %d (range "
             "1-100, the higher "
             "the value, the more thorough the "
             "reasoning)\n\n<｜User｜>%s%s<｜Assistant｜><think>",
             think, user, prompt);
  else
    snprintf(text, cap,
             "<｜begin▁of▁sentence｜><｜User｜>%s%s<｜Assistant｜></think>",
             user, prompt);
}

// ---- passes (src/engine/pass.h) ----

// What belongs to one pass: its flags and positions, the state it works on,
// and the buffers that live across its waits.
#define V(x) {&(x), sizeof(x)}
static const PassVariable pass_own[] = {
    V(verifying),
    V(prompt_pass),
    V(prefill_prune_active),
    V(prefill_prune_end),
    V(ced_first),
    V(ced_active),
    V(ced_compact),
    V(forward_info),
    V(bounded),
    V(bounded_first),
    V(replay_keep),
    V(request_rows),
    V(pass_work_rows),
    V(active),
    V(prefix_capture),
    V(history),
    V(row_state),
    V(row_pos),
    V(nrows),
    V(replay_first),
    V(replaying),
    V(verify_history),
    V(all_logits),
    V(nimgs),
    V(imgs),
    V(held),
    V(held_layers),
    V(step_layer_fast),
    V(HS),
    V(MF),
    V(SEL),
    V(CAND),
    V(IMG),
    V(EC),
    V(ES),
    V(H1),
    V(XQ),
    V(SHO),
    V(RT),
    V(GL),
    V(GP),
    V(PR),
    V(PC),
    V(ETAB),
    V(ATGT),
    V(KWTGT),
    V(FAST_RT),
    V(INDIRECT),
    V(PARTS),
    V(logits),
    V(EROW),
    V(TILES),
    V(PTOK),
    V(PW),
    V(TP),
    V(MAINH),
    V(MXA),
    V(MXN),
    V(MXQ),
    V(DHS),
    V(DMF),
    V(BLK),
    V(DSEL),
    V(DLOG),
    V(DTOK),
    V(DEROW),
    V(GPR),
    V(event),
    V(last_committed),
};
#undef V

// The layers' buffers follow the state of whichever pass runs.
static void rebind(void) {
  if (active && active != bound) bind(active);
}

// A pass's own values: the model's (pass_own, its event among them) and the
// expert store's. A pass runs on a stack of 64 MiB.
Pass *deepseek_pass_new(void (*body)(void *), void *argument) {
  constexpr int OWN = sizeof pass_own / sizeof *pass_own,
                MODEL = OWN + EXPERT_STORE_PASS_VARIABLES;

  PassVariable variables[MODEL];
  memcpy(variables, pass_own, sizeof pass_own);
  expert_store_write_pass_variables(experts_store, variables + OWN);
  Pass *pass = pass_new(body, argument, 64u << 20);
  pass_set_variables(pass, variables, MODEL);
  pass_set_resume_callback(pass, rebind);
  return pass;
}

static Buf *const pass_fixed_buffers[] = {
    &PC,    &GPR,    &ETAB,  &ATGT, &KWTGT, &FAST_RT, &INDIRECT,
    &PARTS, &logits, &MAINH, &MXA,  &MXN,   &MXQ,     &DHS,
    &DMF,   &BLK,    &DSEL,  &DLOG, &DTOK,  &DEROW};
static Buf *const pass_request_buffers[] = {&HS,    &MF,    &SEL,   &CAND, &IMG,
                                            &EC[0], &EC[1], &ES[0], &ES[1]};

// Inside a new pass, before its work: it owns its signals and buffers. The
// buffers that grow with the rows start empty, and the capacity code
// allocates this pass's own; those of a fixed size start as copies, which
// keeps the constant rows some of them hold (the draft's noise tokens).
void deepseek_pass_begin(void) {
  event = gpu_event_new(gpu);
  last_committed = 0;
  expert_store_set_prompt_layer(experts_store, -1);
  active = &parked, history = parked.history;
  memset(history, 0, sizeof active->history);
  held.n = 0, held_layers = 0, nrows = 0, request_rows = 0, pass_work_rows = 0;
  memset(step_layer_fast, 0, sizeof step_layer_fast);
  for (size_t i = 0;
       i < sizeof pass_request_buffers / sizeof *pass_request_buffers; i++)
    *pass_request_buffers[i] = (Buf){0};
  for (size_t i = 0; i < sizeof pass_work_buffers / sizeof *pass_work_buffers;
       i++)
    *pass_work_buffers[i] = (Buf){0};
  for (size_t i = 0; i < sizeof pass_fixed_buffers / sizeof *pass_fixed_buffers;
       i++) {
    Buf outer = *pass_fixed_buffers[i];
    if (!outer.size) continue;
    *pass_fixed_buffers[i] = zeros(outer.size);
    memcpy(pass_fixed_buffers[i]->ptr, outer.ptr, outer.size);
  }
}

// Inside a pass, between two calls: no state stays bound to the pass, and any
// prompt-sized per-pass or shared workspace no longer needed is released so
// other calls and the expert cache can reclaim that memory.
static void deepseek_pass_release(void) {
  if (active != &parked) deepseek_set_state_in_use(&parked);
  int small = small_work_rows();
  if (request_rows > small || pass_work_rows > small) request_capacity(small);
  set_shared_work_demand(pass_current(), 0);
  if (work_rows > small) {
    int target = shared_work_target(small);
    resize_shared_work(target, small, 1);
  }
}

// Inside the pass, after its work has been waited for: frees what it owned and
// shrinks shared work buffers to the remaining active passes' peak demand.
void deepseek_pass_end(void) {
  model_sync();
  held_release();
  set_shared_work_demand(pass_current(), 0);
  for (size_t i = 0;
       i < sizeof pass_request_buffers / sizeof *pass_request_buffers; i++)
    gpu_mark_to_free(pass_request_buffers[i]);
  for (size_t i = 0; i < sizeof pass_work_buffers / sizeof *pass_work_buffers;
       i++)
    gpu_mark_to_free(pass_work_buffers[i]);
  for (size_t i = 0; i < sizeof pass_fixed_buffers / sizeof *pass_fixed_buffers;
       i++)
    gpu_mark_to_free(pass_fixed_buffers[i]);
  gpu_event_free(event);
  int small = small_work_rows();
  if (work_rows > small) {
    int target = shared_work_target(small);
    resize_shared_work(target, small, 1);
  }
}

static void ds_set_other_passes(int passes) {
  other_passes = passes;
  if (experts_store) expert_store_set_other_passes(experts_store, passes);
}

static const char *const ds_types[] = {"deepseek_v41", 0};

static int ds_prepare_image(const char *dir, Media *im, const void *data,
                            size_t len, const char **error) {
  (void)dir;
  return image_open(im, data, len, error);
}

const ModelOps deepseek_ops = {.family = "DeepSeek V4.1",
                               .model_types = ds_types,
                               .media_token = "<｜deepseek_image｜>",
                               .max_drafts = BLOCK,
                               .load = ds_load,
                               .dense_weight_slot = ds_weight_slot,
                               .set_request_running = ds_active,
                               .read_counters = ds_counters,
                               .expert_store_bytes = ds_cache_bytes,
                               .read_last_plan = ds_plan,
                               .read_routes = deepseek_read_routes,
                               .vocab_size = ds_vocab,
                               .max_rows = ds_max_rows,
                               .max_verify = ds_max_verify,
                               .drafts_per_pass = ds_draft_block,
                               .rewind_margin = ds_rewind,
                               .is_stop_token = ds_stop,
                               .state_new = ds_state_new,
                               .state_free = ds_state_free,
                               .state_bytes = ds_state_bytes,
                               .state_copy_bytes = ds_state_copy_bytes,
                               .state_copy = ds_state_copy,
                               .snapshot_take = ds_snapshot_take,
                               .snapshot_restore = ds_snapshot_restore,
                               .snapshot_free = ds_snapshot_free,
                               .snapshot_bytes = ds_snapshot_bytes,
                               .snapshot_logits = ds_snapshot_logits,
                               .state_version = 1,
                               .write_state_regions = ds_state_regions,
                               .write_snapshot_parts = ds_snapshot_parts,
                               .snapshot_new_empty = ds_snapshot_alloc,
                               .prefill = ds_prefill,
                               .replay_rows = deepseek_replay_rows,
                               .replay_start = deepseek_replay_start,
                               .decode_rows = ds_rows,
                               .propose_drafts = ds_draft,
                               .verify = ds_verify,
                               .accept = ds_accept,
                               .set_history = ds_seek,
                               .run_idle_work = ds_idle,
                               .print_report = ds_report,
                               .prepare_media = ds_prepare_image,
                               .encode_media = deepseek_encode_image,
                               .set_prefill_media = deepseek_set_prefill_images,
                               .render_chat_turn = ds_chat,
                               .run_bench = deepseek_run_bench,
                               .pass_new = deepseek_pass_new,
                               .pass_begin = deepseek_pass_begin,
                               .pass_end = deepseek_pass_end,
                               .pass_release = deepseek_pass_release,
                               .set_other_passes = ds_set_other_passes};
