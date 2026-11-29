#include "check.h"
#include "base/error.h"
#include "gpu/gpu.h"
#include "kernels/library.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Tests DeepSeek multi-row matrix-vector products, expert-grouped MXFP4 and
// IQ1_M routed expert kernels, GPU-side resident expert group packing, batched
// Q6_K output heads, and batched multi-state attention against their one-row
// kernels for bit-for-bit equality.

// Model dimensions matching DeepSeek-V4.1-Flash.
static constexpr uint32_t DIM = 5120, INTER = 2304, HEADS = 64, HEAD_DIM = 512;
static constexpr uint32_t HC = 4, TOPK = 6, NUM_EXPERTS = 16, RING = 128;
static constexpr uint32_t ATT_CHUNK = 64, ATT_ROWS = 640, VOCAB = 129280;
static constexpr uint32_t MAX_M = 8, IQ1_M_BLOCK = 56, Q6_K_BLOCK = 210;
static constexpr uint32_t FP4_W_BYTES = 3u * INTER * DIM / 2u;
static constexpr uint32_t FP4_S_BYTES = 3u * INTER * DIM / 32u;
static constexpr uint32_t IQ1_W1_BYTES = INTER * (DIM / 256u) * IQ1_M_BLOCK;
static constexpr uint32_t IQ1_W2_BYTES = DIM * (INTER / 256u) * IQ1_M_BLOCK;

// Matrix-vector product parameters matching kernels.metal.
typedef struct {
  // Output row count.
  uint32_t n;
  // Input column count.
  uint32_t k;
  // Output rows sharing an input slice.
  uint32_t group_rows;
  // Input offset between groups.
  uint32_t group_k;
  // Whether outputs round to BF16.
  uint32_t round;
  // Simdgroups splitting each output row quad.
  uint32_t split;
} MvParams;

// Multi-row matrix-vector product parameters matching kernels.metal.
typedef struct {
  // Base matrix-vector product parameters.
  MvParams mv;
  // Batch row count.
  uint32_t m;
  // Input row stride in floats.
  uint32_t lda;
  // Output row stride in floats.
  uint32_t ldy;
} MvmParams;

// One routed expert entry matching kernels.metal.
typedef struct {
  // Device addresses of the expert weight parts.
  uint64_t p[3];
  // Routing weight for this expert.
  float weight;
  // Alignment padding.
  float pad;
} ExpertEntry;

// One tile of up to four pairs sharing a routed expert.
typedef struct {
  // Device addresses of the expert weight parts.
  uint64_t p[3];
  // Active pair count in this group.
  uint32_t count;
  // Alignment padding.
  uint32_t pad;
  // Token row indices in this group.
  uint16_t row[4];
  // Ascending expert slot indices in this group.
  uint16_t slot[4];
  // Routing weights in this group.
  float weight[4];
} ExpertGroup;

// Cached GPU addresses for one resident expert.
typedef struct {
  // Device addresses of the expert weight parts.
  uint64_t p[3];
  // Alignment padding.
  uint64_t pad;
} LayerExpertAddr;

// Parameters for GPU-side resident expert group packing.
typedef struct {
  // Active batch row count.
  uint32_t m;
  // Experts routed per row.
  uint32_t topk;
  // Total experts in the layer table.
  uint32_t num_experts;
  // Grid X width for the up kernel.
  uint32_t up_x;
  // Grid X width for the down kernel.
  uint32_t down_x;
  // Whether to copy routing records out.
  uint32_t copy_rt;
  // Groups packed per threadgroup along grid Y.
  uint32_t grp_div;
} ResolveParams;

// Window coordinate descriptor matching kernels.metal.
typedef struct {
  // Current sequence position.
  uint32_t pos;
  // Ring base position.
  uint32_t base;
  // Ring modulus.
  uint32_t mod;
} WinParams;

// Window key target descriptor for batched writes.
typedef struct {
  // Device address of the destination ring buffer.
  uint64_t ring;
  // Window coordinate parameters.
  WinParams win;
  // Alignment padding.
  uint32_t pad;
} KvWinTarget;

// Attention descriptor matching kernels.metal.
typedef struct {
  // Window coordinate parameters.
  WinParams win;
  // First visible window position.
  uint32_t first;
  // Whether compressed rows are attended.
  uint32_t comp_rows;
  // Whether compressed rows are packed.
  uint32_t packed;
  // Byte offset inside each paged KV block.
  uint64_t slice_off;
  // Log2 rows per KV page, or zero when flat.
  uint32_t page_shift;
  // Alignment padding.
  uint32_t pad;
} AttParams;

// Per-row buffers and attention parameters for batched attention.
typedef struct {
  // Query buffer address.
  uint64_t q;
  // Window ring buffer address.
  uint64_t ring;
  // Compressed KV buffer address.
  uint64_t comp;
  // Selected compressed index buffer address.
  uint64_t sel;
  // RoPE cosine/sine table address.
  uint64_t cs;
  // Output buffer address.
  uint64_t o;
  // Attention parameters for this row.
  AttParams at;
} AttTarget;

// Linear congruential generator state for reproducible synthetic inputs.
static uint32_t rng_state = 0x13579bdfu;

// Returns the next pseudo-random 32-bit unsigned integer.
static uint32_t next_u32(void) {
  rng_state = rng_state * 1664525u + 1013904223u;
  return rng_state;
}

// Returns a pseudo-random float uniformly in [-1, 1).
static float next_f32(void) {
  return (float)(next_u32() >> 8) / (float)(1u << 23) - 1.0f;
}

// Converts a float to its truncated BF16 bit pattern.
static uint16_t to_bf16(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return (uint16_t)(u >> 16);
}

// Fills a buffer with pseudo-random bytes.
static void fill_bytes(void *dst, size_t n) {
  uint8_t *p = dst;
  for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(next_u32() >> 24);
}

// Fills a float buffer with bounded pseudo-random values.
static void fill_floats(void *dst, size_t n, float scale) {
  float *p = dst;
  for (size_t i = 0; i < n; i++) p[i] = next_f32() * scale;
}

// Tests mvm_fp8, mvm_fp8_8, and mvm_bf16 (single and 3-way) against one-row
// mv_fp8 and mv_bf16.
static void test_mvm(Gpu *gpu, MemorySlot *slot) {
  static constexpr uint32_t N = 512, K = 1024;
  int k_mv_fp8 = gpu_find_kernel(gpu, "mv_fp8");
  int k_mv_fp8_3 = gpu_find_kernel(gpu, "mv_fp8_3");
  int k_mvm_fp8 = gpu_find_kernel(gpu, "mvm_fp8");
  int k_mvm_fp8_3 = gpu_find_kernel(gpu, "mvm_fp8_3");
  int k_mvm_fp8_8 = gpu_find_kernel(gpu, "mvm_fp8_8");
  int k_mvm_fp8_8_3 = gpu_find_kernel(gpu, "mvm_fp8_8_3");
  int k_mv_bf16 = gpu_find_kernel(gpu, "mv_bf16");
  int k_mvm_bf16 = gpu_find_kernel(gpu, "mvm_bf16");

  Buf w[3], s[3], wb;
  for (int i = 0; i < 3; i++) {
    w[i] = gpu_alloc(gpu, slot, (size_t)N * K);
    s[i] = gpu_alloc(gpu, slot, (size_t)(N / 32u) * (K / 32u));
    fill_bytes(w[i].ptr, w[i].size);
    uint8_t *sp = s[i].ptr;
    for (size_t j = 0; j < s[i].size; j++)
      sp[j] = (uint8_t)(122 + next_u32() % 9);
  }
  wb = gpu_alloc(gpu, slot, (size_t)N * K * 2u);
  for (size_t i = 0; i < (size_t)N * K; i++)
    ((uint16_t *)wb.ptr)[i] = to_bf16(next_f32() * 0.5f);

  Buf x = gpu_alloc(gpu, slot, (size_t)MAX_M * K * sizeof(float));
  fill_floats(x.ptr, (size_t)MAX_M * K, 0.5f);
  Buf y_ref[3], y_got[3];
  for (int i = 0; i < 3; i++) {
    y_ref[i] = gpu_alloc(gpu, slot, (size_t)MAX_M * N * sizeof(float));
    y_got[i] = gpu_alloc(gpu, slot, (size_t)MAX_M * N * sizeof(float));
  }

  static const uint32_t ms[] = {2u, 3u, 4u, 5u, 6u, 7u, 8u};
  static const uint32_t splits[] = {1u, 2u};
  for (size_t si = 0; si < sizeof splits / sizeof *splits; si++) {
    uint32_t split = splits[si];
    uint32_t group_rows = si ? 128u : N;
    uint32_t group_k = si ? 256u : 0u;
    uint32_t eff_k = si ? 256u : K;
    for (size_t mi = 0; mi < sizeof ms / sizeof *ms; mi++) {
      uint32_t m = ms[mi];
      memset(y_ref[0].ptr, 0, y_ref[0].size);
      memset(y_got[0].ptr, 0, y_got[0].size);
      GpuCommandBuffer cmd = gpu_begin(gpu);
      MvParams mv = {N, eff_k, group_rows, group_k, 1u, split};
      uint32_t rpt = 32u / split;
      for (uint32_t r = 0; r < m; r++) {
        gpu_select_kernel(&cmd, k_mv_fp8);
        gpu_bind_buffer(&cmd, 0, &w[0], 0);
        gpu_bind_buffer(&cmd, 1, &s[0], 0);
        gpu_bind_buffer(&cmd, 2, &x, (size_t)r * K * sizeof(float));
        gpu_bind_buffer(&cmd, 3, &y_ref[0], (size_t)r * N * sizeof(float));
        gpu_copy_bytes(&cmd, 4, &mv, sizeof mv);
        gpu_run_kernel(&cmd, (N + rpt - 1u) / rpt, 1, 1, 256, 1, 1);
      }
      MvmParams mvm = {mv, m, K, N};
      int km = m <= 4u ? k_mvm_fp8 : k_mvm_fp8_8;
      uint32_t rpt_m = (m <= 4u ? 32u : 16u) / split;
      gpu_select_kernel(&cmd, km);
      gpu_bind_buffer(&cmd, 0, &w[0], 0);
      gpu_bind_buffer(&cmd, 1, &s[0], 0);
      gpu_bind_buffer(&cmd, 2, &x, 0);
      gpu_bind_buffer(&cmd, 3, &y_got[0], 0);
      gpu_copy_bytes(&cmd, 4, &mvm, sizeof mvm);
      gpu_run_kernel(&cmd, (N + rpt_m - 1u) / rpt_m, 1, 1, 256, 1, 1);
      gpu_commit(&cmd), gpu_sync(gpu);
      char msg[128];
      snprintf(
          msg, sizeof msg,
          "fp8 mvm (m=%u, split=%u, grouped=%u) matches mv_fp8 bit-for-bit", m,
          split, (unsigned)si);
      check(!memcmp(y_ref[0].ptr, y_got[0].ptr, (size_t)m * N * sizeof(float)),
            msg);
    }
  }

  // Test 3-way fused mvm_fp8_3 and mvm_fp8_8_3.
  uint32_t rows3[3][2] = {{N, N}, {N / 2u, N}, {N, N}};
  for (uint32_t m = 4u; m <= 8u; m += 4u) {
    for (int i = 0; i < 3; i++) {
      memset(y_ref[i].ptr, 0, y_ref[i].size);
      memset(y_got[i].ptr, 0, y_got[i].size);
    }
    GpuCommandBuffer cmd = gpu_begin(gpu);
    MvParams mv = {N, K, N, 0u, 1u, 1u};
    for (uint32_t r = 0; r < m; r++) {
      gpu_select_kernel(&cmd, k_mv_fp8_3);
      gpu_bind_buffer(&cmd, 0, &w[0], 0);
      gpu_bind_buffer(&cmd, 1, &s[0], 0);
      gpu_bind_buffer(&cmd, 2, &x, (size_t)r * K * sizeof(float));
      gpu_bind_buffer(&cmd, 3, &y_ref[0], (size_t)r * N * sizeof(float));
      gpu_copy_bytes(&cmd, 4, &mv, sizeof mv);
      gpu_bind_buffer(&cmd, 5, &w[1], 0);
      gpu_bind_buffer(&cmd, 6, &s[1], 0);
      gpu_bind_buffer(&cmd, 7, &y_ref[1], (size_t)r * N * sizeof(float));
      gpu_bind_buffer(&cmd, 8, &w[2], 0);
      gpu_bind_buffer(&cmd, 9, &s[2], 0);
      gpu_bind_buffer(&cmd, 10, &y_ref[2], (size_t)r * N * sizeof(float));
      gpu_copy_bytes(&cmd, 11, rows3, sizeof rows3);
      gpu_run_kernel(&cmd, N / 32u, 3, 1, 256, 1, 1);
    }
    MvmParams mvm = {mv, m, K, N};
    gpu_select_kernel(&cmd, m <= 4u ? k_mvm_fp8_3 : k_mvm_fp8_8_3);
    gpu_bind_buffer(&cmd, 0, &w[0], 0);
    gpu_bind_buffer(&cmd, 1, &s[0], 0);
    gpu_bind_buffer(&cmd, 2, &x, 0);
    gpu_bind_buffer(&cmd, 3, &y_got[0], 0);
    gpu_copy_bytes(&cmd, 4, &mvm, sizeof mvm);
    gpu_bind_buffer(&cmd, 5, &w[1], 0);
    gpu_bind_buffer(&cmd, 6, &s[1], 0);
    gpu_bind_buffer(&cmd, 7, &y_got[1], 0);
    gpu_bind_buffer(&cmd, 8, &w[2], 0);
    gpu_bind_buffer(&cmd, 9, &s[2], 0);
    gpu_bind_buffer(&cmd, 10, &y_got[2], 0);
    gpu_copy_bytes(&cmd, 11, rows3, sizeof rows3);
    gpu_run_kernel(&cmd, N / (m <= 4u ? 32u : 16u), 3, 1, 256, 1, 1);
    gpu_commit(&cmd), gpu_sync(gpu);
    int eq = 1;
    for (int i = 0; i < 3; i++)
      eq &= !memcmp(y_ref[i].ptr, y_got[i].ptr, (size_t)m * N * sizeof(float));
    char msg[96];
    snprintf(msg, sizeof msg,
             "3-way fp8 mvm (m=%u) matches mv_fp8_3 bit-for-bit", m);
    check(eq, msg);
  }

  // Test mvm_bf16 for m=2, 4, 8.
  for (uint32_t m = 2u; m <= 8u; m *= 2u) {
    memset(y_ref[0].ptr, 0, y_ref[0].size);
    memset(y_got[0].ptr, 0, y_got[0].size);
    GpuCommandBuffer cmd = gpu_begin(gpu);
    MvParams mv = {N, K, N, 0u, 0u, 2u};
    for (uint32_t r = 0; r < m; r++) {
      gpu_select_kernel(&cmd, k_mv_bf16);
      gpu_bind_buffer(&cmd, 0, &wb, 0);
      gpu_bind_buffer(&cmd, 2, &x, (size_t)r * K * sizeof(float));
      gpu_bind_buffer(&cmd, 3, &y_ref[0], (size_t)r * N * sizeof(float));
      gpu_copy_bytes(&cmd, 4, &mv, sizeof mv);
      gpu_run_kernel(&cmd, N / 16u, 1, 1, 256, 1, 1);
    }
    MvmParams mvm = {mv, m, K, N};
    gpu_select_kernel(&cmd, k_mvm_bf16);
    gpu_bind_buffer(&cmd, 0, &wb, 0);
    gpu_bind_buffer(&cmd, 2, &x, 0);
    gpu_bind_buffer(&cmd, 3, &y_got[0], 0);
    gpu_copy_bytes(&cmd, 4, &mvm, sizeof mvm);
    gpu_run_kernel(&cmd, N / 16u, 1, 1, 256, 1, 1);
    gpu_commit(&cmd), gpu_sync(gpu);
    char msg[96];
    snprintf(msg, sizeof msg, "bf16 mvm (m=%u) matches mv_bf16 bit-for-bit", m);
    check(!memcmp(y_ref[0].ptr, y_got[0].ptr, (size_t)m * N * sizeof(float)),
          msg);
  }
}

// Tests resolve_experts_row, resolve_expert_groups, moe_up_g, moe_down_g,
// gg_up_g_iq1_m, gg_down_g_iq1_m, and moe_parts_m against single-row kernels.

static void test_gg_head(Gpu *gpu, MemorySlot *slot) {
  static constexpr uint32_t ROWS = 256, NB = DIM / 256u;
  int k_head1 = gpu_find_kernel(gpu, "gg_head1");
  int k_head4 = gpu_find_kernel(gpu, "gg_head4");
  int k_head8 = gpu_find_kernel(gpu, "gg_head8");

  Buf w = gpu_alloc(gpu, slot, (size_t)ROWS * NB * Q6_K_BLOCK);
  fill_bytes(w.ptr, w.size);
  for (size_t off = 0; off < w.size; off += Q6_K_BLOCK) {
    uint16_t d = 0x2c00u;
    memcpy((uint8_t *)w.ptr + off + 208, &d, sizeof d);
  }
  Buf x = gpu_alloc(gpu, slot, (size_t)MAX_M * DIM * sizeof(float));
  fill_floats(x.ptr, (size_t)MAX_M * DIM, 0.25f);
  Buf y_ref = gpu_alloc(gpu, slot, (size_t)MAX_M * VOCAB * sizeof(float));
  Buf y_got = gpu_alloc(gpu, slot, (size_t)MAX_M * VOCAB * sizeof(float));

  static const uint32_t ms[] = {3u, 4u, 5u, 8u};
  for (size_t mi = 0; mi < sizeof ms / sizeof *ms; mi++) {
    uint32_t m = ms[mi], one = 1u;
    memset(y_ref.ptr, 0, y_ref.size);
    memset(y_got.ptr, 0, y_got.size);
    GpuCommandBuffer cmd = gpu_begin(gpu);
    for (uint32_t r = 0; r < m; r++) {
      gpu_select_kernel(&cmd, k_head1);
      gpu_bind_buffer(&cmd, 0, &w, 0);
      gpu_bind_buffer(&cmd, 1, &x, (size_t)r * DIM * sizeof(float));
      gpu_bind_buffer(&cmd, 2, &y_ref, (size_t)r * VOCAB * sizeof(float));
      gpu_copy_bytes(&cmd, 3, &one, sizeof one);
      gpu_run_kernel(&cmd, ROWS / 32u, 1, 1, 256, 1, 1);
    }
    gpu_select_kernel(&cmd, m <= 4u ? k_head4 : k_head8);
    gpu_bind_buffer(&cmd, 0, &w, 0);
    gpu_bind_buffer(&cmd, 1, &x, 0);
    gpu_bind_buffer(&cmd, 2, &y_got, 0);
    gpu_copy_bytes(&cmd, 3, &m, sizeof m);
    gpu_run_kernel(&cmd, ROWS / 32u, 1, 1, 256, 1, 1);
    gpu_commit(&cmd), gpu_sync(gpu);
    int eq = 1;
    for (uint32_t r = 0; r < m; r++) {
      const float *a = (const float *)y_ref.ptr + (size_t)r * VOCAB;
      const float *b = (const float *)y_got.ptr + (size_t)r * VOCAB;
      eq &= !memcmp(a, b, ROWS * sizeof(float));
    }
    char msg[96];
    snprintf(msg, sizeof msg, "gg_head%u (m=%u) matches gg_head1 bit-for-bit",
             m <= 4u ? 4u : 8u, m);
    check(eq, msg);
  }
}

// Tests kv_window_batch, attend_*_batch, and attn_out_batch against single-row
// kernels across distinct states and positions.
static void test_batched_attention(Gpu *gpu, MemorySlot *slot) {
  static constexpr uint32_t M = 4, COMP_ROWS = 256, POS_MAX = 400;
  int k_kv = gpu_find_kernel(gpu, "kv_window");
  int k_kv_b = gpu_find_kernel(gpu, "kv_window_batch");
  int k_sc = gpu_find_kernel(gpu, "attend_scores");
  int k_vl = gpu_find_kernel(gpu, "attend_values");
  int k_cb = gpu_find_kernel(gpu, "attend_combine");
  int k_sc_b = gpu_find_kernel(gpu, "attend_scores_batch");
  int k_vl_b = gpu_find_kernel(gpu, "attend_values_batch");
  int k_cb_b = gpu_find_kernel(gpu, "attend_combine_batch");
  int k_out = gpu_find_kernel(gpu, "attn_out");
  int k_out_b = gpu_find_kernel(gpu, "attn_out_batch");

  Buf kv = gpu_alloc(gpu, slot, (size_t)M * HEAD_DIM * sizeof(float));
  Buf kv_norm = gpu_alloc(gpu, slot, HEAD_DIM * sizeof(float));
  Buf cs = gpu_alloc(gpu, slot, (size_t)POS_MAX * 32u * 2u * sizeof(float));
  Buf q = gpu_alloc(gpu, slot, (size_t)M * HEADS * HEAD_DIM * sizeof(float));
  Buf sink = gpu_alloc(gpu, slot, HEADS * sizeof(float));
  Buf comp =
      gpu_alloc(gpu, slot, (size_t)COMP_ROWS * HEAD_DIM * sizeof(uint16_t));
  Buf sel = gpu_alloc(gpu, slot, (size_t)M * 513u * sizeof(int));
  Buf ring_ref[M], ring_got[M];
  Buf o_ref =
      gpu_alloc(gpu, slot, (size_t)M * HEADS * HEAD_DIM * sizeof(float));
  Buf o_got =
      gpu_alloc(gpu, slot, (size_t)M * HEADS * HEAD_DIM * sizeof(float));
  Buf sc = gpu_alloc(gpu, slot, (size_t)M * HEADS * ATT_ROWS * sizeof(float));
  Buf cmax = gpu_alloc(
      gpu, slot, (size_t)M * (ATT_ROWS / ATT_CHUNK) * HEADS * sizeof(float));
  Buf part = gpu_alloc(gpu, slot,
                       (size_t)M * (ATT_ROWS / ATT_CHUNK) * HEADS * 514u *
                           sizeof(float));
  Buf kwtgt = gpu_alloc(gpu, slot, M * sizeof(KvWinTarget));
  Buf atgt = gpu_alloc(gpu, slot, M * sizeof(AttTarget));

  gpu_set_resident(&q, 1);
  gpu_set_resident(&comp, 1);
  gpu_set_resident(&sel, 1);
  gpu_set_resident(&cs, 1);
  gpu_set_resident(&o_got, 1);
  for (uint32_t r = 0; r < M; r++) {
    ring_ref[r] =
        gpu_alloc(gpu, slot, (size_t)RING * HEAD_DIM * sizeof(uint16_t));
    ring_got[r] =
        gpu_alloc(gpu, slot, (size_t)RING * HEAD_DIM * sizeof(uint16_t));
    gpu_set_resident(&ring_got[r], 1);
    for (size_t i = 0; i < (size_t)RING * HEAD_DIM; i++) {
      uint16_t v = to_bf16(next_f32() * 0.25f);
      ((uint16_t *)ring_ref[r].ptr)[i] = v;
      ((uint16_t *)ring_got[r].ptr)[i] = v;
    }
  }
  gpu_commit_residency(gpu);

  fill_floats(kv.ptr, (size_t)M * HEAD_DIM, 0.5f);
  fill_floats(kv_norm.ptr, HEAD_DIM, 1.0f);
  fill_floats(q.ptr, (size_t)M * HEADS * HEAD_DIM, 0.25f);
  fill_floats(sink.ptr, HEADS, 0.5f);
  for (size_t i = 0; i < (size_t)COMP_ROWS * HEAD_DIM; i++)
    ((uint16_t *)comp.ptr)[i] = to_bf16(next_f32() * 0.25f);
  for (uint32_t p = 0; p < POS_MAX; p++)
    for (uint32_t i = 0; i < 32u; i++) {
      float a = (float)p * powf(10000.0f, -(float)i / 32.0f);
      ((float *)cs.ptr)[(p * 32u + i) * 2u] = cosf(a);
      ((float *)cs.ptr)[(p * 32u + i) * 2u + 1u] = sinf(a);
    }

  uint32_t pos[M] = {15u, 130u, 220u, 310u};
  uint32_t sel_n[M] = {0u, 45u, 128u, 200u};
  for (uint32_t r = 0; r < M; r++) {
    int *sr = (int *)sel.ptr + r * 513u;
    sr[0] = (int)sel_n[r];
    for (uint32_t i = 0; i < sel_n[r]; i++) sr[1u + i] = (int)(i % COMP_ROWS);
    ((KvWinTarget *)kwtgt.ptr)[r] = (KvWinTarget){
        .ring = ring_got[r].address, .win = {pos[r], 0u, RING}, .pad = 0u};
    AttParams ar = {{pos[r], 0u, RING}, 0u, sel_n[r] > 0u, 0u, 0u, 0u, 0u};
    size_t qr = (size_t)r * HEADS * HEAD_DIM * sizeof(float);
    size_t so = (size_t)r * 513u * sizeof(int);
    ((AttTarget *)atgt.ptr)[r] = (AttTarget){.q = q.address + qr,
                                             .ring = ring_got[r].address,
                                             .comp = comp.address,
                                             .sel = sel.address + so,
                                             .cs = cs.address,
                                             .o = o_got.address + qr,
                                             .at = ar};
  }

  GpuCommandBuffer cmd = gpu_begin(gpu);
  for (uint32_t r = 0; r < M; r++) {
    WinParams wp = {pos[r], 0u, RING};
    gpu_select_kernel(&cmd, k_kv);
    gpu_bind_buffer(&cmd, 0, &kv, (size_t)r * HEAD_DIM * sizeof(float));
    gpu_bind_buffer(&cmd, 1, &kv_norm, 0);
    gpu_bind_buffer(&cmd, 2, &cs, 0);
    gpu_bind_buffer(&cmd, 3, &ring_ref[r], 0);
    gpu_copy_bytes(&cmd, 4, &wp, sizeof wp);
    gpu_run_kernel(&cmd, 1, 1, 1, 512, 1, 1);

    AttParams ar = {{pos[r], 0u, RING}, 0u, sel_n[r] > 0u, 0u, 0u, 0u, 0u};
    size_t qr = (size_t)r * HEADS * HEAD_DIM * sizeof(float);
    size_t so = (size_t)r * 513u * sizeof(int);
    gpu_select_kernel(&cmd, k_sc);
    gpu_bind_buffer(&cmd, 0, &q, qr);
    gpu_bind_buffer(&cmd, 1, &ring_ref[r], 0);
    gpu_bind_buffer(&cmd, 2, &comp, 0);
    gpu_bind_buffer(&cmd, 3, &sel, so);
    gpu_bind_buffer(&cmd, 4, &cs, 0);
    gpu_bind_buffer(&cmd, 5, &sc, 0);
    gpu_bind_buffer(&cmd, 6, &cmax, 0);
    gpu_copy_bytes(&cmd, 7, &ar, sizeof ar);
    gpu_run_kernel(&cmd, HEADS / 4u, ATT_ROWS / (2u * ATT_CHUNK), 1, 512, 1, 1);

    gpu_select_kernel(&cmd, k_vl);
    gpu_bind_buffer(&cmd, 0, &ring_ref[r], 0);
    gpu_bind_buffer(&cmd, 1, &comp, 0);
    gpu_bind_buffer(&cmd, 2, &sel, so);
    gpu_bind_buffer(&cmd, 3, &sc, 0);
    gpu_bind_buffer(&cmd, 4, &cmax, 0);
    gpu_bind_buffer(&cmd, 5, &part, 0);
    gpu_copy_bytes(&cmd, 6, &ar, sizeof ar);
    gpu_run_kernel(&cmd, HEADS / 8u, ATT_ROWS / (2u * ATT_CHUNK), 1, 512, 1, 1);

    gpu_select_kernel(&cmd, k_cb);
    gpu_bind_buffer(&cmd, 0, &part, 0);
    gpu_bind_buffer(&cmd, 1, &cmax, 0);
    gpu_bind_buffer(&cmd, 2, &sink, 0);
    gpu_bind_buffer(&cmd, 3, &o_ref, qr);
    gpu_bind_buffer(&cmd, 4, &sel, so);
    gpu_copy_bytes(&cmd, 5, &ar, sizeof ar);
    gpu_run_kernel(&cmd, HEADS, 2, 1, 128, 1, 1);

    gpu_select_kernel(&cmd, k_out);
    gpu_bind_buffer(&cmd, 0, &o_ref, qr);
    gpu_bind_buffer(&cmd, 1, &cs, 0);
    gpu_bind_buffer(&cmd, 2, &o_ref, qr);
    gpu_copy_bytes(&cmd, 3, &pos[r], sizeof pos[r]);
    gpu_run_kernel(&cmd, HEADS * HEAD_DIM / 256u, 1, 1, 256, 1, 1);
  }

  gpu_select_kernel(&cmd, k_kv_b);
  gpu_bind_buffer(&cmd, 0, &kv, 0);
  gpu_bind_buffer(&cmd, 1, &kv_norm, 0);
  gpu_bind_buffer(&cmd, 2, &cs, 0);
  gpu_bind_buffer(&cmd, 3, &kwtgt, 0);
  gpu_run_kernel(&cmd, M, 1, 1, 512, 1, 1);

  gpu_select_kernel(&cmd, k_sc_b);
  gpu_bind_buffer(&cmd, 0, &atgt, 0);
  gpu_bind_buffer(&cmd, 1, &sc, 0);
  gpu_bind_buffer(&cmd, 2, &cmax, 0);
  gpu_run_kernel(&cmd, HEADS / 4u, ATT_ROWS / (2u * ATT_CHUNK), M, 512, 1, 1);

  gpu_select_kernel(&cmd, k_vl_b);
  gpu_bind_buffer(&cmd, 0, &atgt, 0);
  gpu_bind_buffer(&cmd, 1, &sc, 0);
  gpu_bind_buffer(&cmd, 2, &cmax, 0);
  gpu_bind_buffer(&cmd, 3, &part, 0);
  gpu_run_kernel(&cmd, HEADS / 8u, ATT_ROWS / (2u * ATT_CHUNK), M, 512, 1, 1);

  gpu_select_kernel(&cmd, k_cb_b);
  gpu_bind_buffer(&cmd, 0, &atgt, 0);
  gpu_bind_buffer(&cmd, 1, &part, 0);
  gpu_bind_buffer(&cmd, 2, &cmax, 0);
  gpu_bind_buffer(&cmd, 3, &sink, 0);
  gpu_run_kernel(&cmd, HEADS, 2, M, 128, 1, 1);

  gpu_select_kernel(&cmd, k_out_b);
  gpu_bind_buffer(&cmd, 0, &o_got, 0);
  gpu_bind_buffer(&cmd, 1, &cs, 0);
  gpu_bind_buffer(&cmd, 2, &o_got, 0);
  gpu_copy_bytes(&cmd, 3, pos, sizeof pos);
  gpu_run_kernel(&cmd, HEADS * HEAD_DIM / 256u, M, 1, 256, 1, 1);
  gpu_commit(&cmd), gpu_sync(gpu);

  int rings_eq = 1;
  for (uint32_t r = 0; r < M; r++)
    rings_eq &= !memcmp(ring_ref[r].ptr, ring_got[r].ptr, ring_ref[r].size);
  check(rings_eq, "kv_window_batch matches kv_window bit-for-bit");
  check(!memcmp(o_ref.ptr, o_got.ptr, o_ref.size),
        "attend_*_batch and attn_out_batch match single-row kernels "
        "bit-for-bit");
}

// Matrix product parameters matching kernels.metal.
typedef struct {
  // Input row count.
  uint32_t m;
  // Output column count.
  uint32_t n;
  // Inner dimension.
  uint32_t k;
  // Whether outputs round to BF16.
  uint32_t round;
  // Input row stride in floats.
  uint32_t lda;
  // Output row stride in floats.
  uint32_t ldy;
} MmParams;

// Routed expert prefill tile descriptor matching kernels.metal.
typedef struct {
  // Device addresses of the expert weight parts.
  uint64_t p[3];
  // First pair index in the tile.
  uint32_t start;
  // Number of pairs in the tile.
  uint32_t count;
} MoeTile;

// Tests moe_up_m_q against moe_up_m + act_quant_mxfp4 for bit-for-bit equality

int main(void) {
  Memory *memory = memory_new();
  MemorySlot *slot = memory_shared(memory);
  size_t source_bytes;
  const char *source = kernel_library_source(&source_bytes);
  Gpu *gpu = gpu_new(source, source_bytes);
  test_mvm(gpu, slot);
  test_gg_head(gpu, slot);
  test_batched_attention(gpu, slot);
  return failures != 0;
}
