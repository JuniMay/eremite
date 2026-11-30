#include "check.h"
#include "base/clock.h"
#include "base/error.h"
#include "engine/kv_pages.h"
#include "gpu/gpu.h"
#include "kernels/library.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Tests every Inkling-2-Mini text backbone Metal kernel in
// src/kernels/inkling2.metal against an independent CPU reference.

// Attention and model constants matching src/kernels/inkling2.metal.
static constexpr uint32_t HEADS = 24, KV_HEADS = 8, GQA = HEADS / KV_HEADS,
                          HEAD_DIM = 128, Q_DIM = HEADS * HEAD_DIM,
                          KV_DIM = KV_HEADS * HEAD_DIM, D_REL = 16,
                          REL_EXTENT = 1024, WINDOW = 1024, SCONV_K = 4,
                          EXPERTS = 128, TOPK = 8, NVFP4_BLOCK = 16,
                          MXFP8_BLOCK = 32;

// Threadgroup sizes and tile alignments matching src/kernels/inkling2.metal.
static constexpr uint32_t ROW_THREADS = 256, QKVR_THREADS = 128,
                          QKVR_HEADS = HEADS + 2 * KV_HEADS + HEADS,
                          DECODE_THREADS = 128, COMBINE_THREADS = 32,
                          PREFILL_THREADS = 128, PREFILL_Q_GROUP = 64,
                          Q_PAD = 64, MV_THREADS = 256, MV_ROWS_PER_TG = 32,
                          MM_THREADS = 128, MM_TILE = 64, MM_BF16_TILE_N = 64,
                          PART_FLOATS = 130, ELEM_THREADS = 256,
                          ROUTE_THREADS = 128, VEC4_WIDTH = 4, E2M1_MASK = 0xFu,
                          E2M1_SHIFT = 4, FP8_EXP_BIAS = 127,
                          BF16_ROUND_MASK = 0xFFFF0000u, BF16_HALF = 0x7FFFu,
                          BF16_SHIFT = 16;

// Numerical constants from config.json and modeling_inkling2.py.
static constexpr float RMS_EPS = 1e-6f, CLIP_EPS = 1e-6f,
                       QK_CLIP = 22.627416997969522f, REL_CLIP = 8.0f,
                       LOG_FLOOR = 8192.0f, LOG_ALPHA = 0.1f, GATE_CAP = 4.0f,
                       UP_CAP = 25.0f, ROUTE_SCALE = 8.0f, ROUTE_EPS = 1e-20f,
                       LOGIT_CAP = 30.0f,
                       STATIC_SCONV_SCALE = 0.44721359549995793f,
                       DYNAMIC_SCONV_SCALE = 0.33333333333333331f;

// Verification tolerances for FP32 and BF16-rounded kernel outputs.
static constexpr float TOL_F32 = 1e-4f, TOL_BF16 = 3e-2f, TOL_ATTN = 2e-2f,
                       TOL_FP8_VS_BF16 = 0.15f;

// Packed FP8 E4M3 KV cache row geometry matching src/kernels/inkling2.metal.
static constexpr uint32_t FP8_KV_SCALES_OFF = KV_DIM,
                          FP8_KV_ROW_BYTES = KV_DIM + KV_HEADS * 2;
static constexpr float FP8_SCALE_FACTOR = 256.0f, FP8_MAX_VAL = 448.0f;

// NVFP4 E2M1 lookup table (core_model_loading.py
// Inkling2LoopDequantizeExperts).
static const float E2M1_TABLE[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Kernel parameter structs matching src/kernels/inkling2.metal.
typedef struct {
  // Row width in floats and whether to round outputs to BF16.
  uint32_t dim, round;
  // RMSNorm epsilon.
  float eps;
} NormParam;

typedef struct {
  // Active rows, block row stride, hidden width, completed blocks, queries.
  uint32_t rows, block_stride, dim, nblocks, nqueries;
  // Output row stride between queries.
  uint32_t out_row_stride;
  // Unweighted RMSNorm epsilon.
  float eps;
} AttnResParam;

typedef struct {
  // Active rows, hidden width and bottleneck gate rank.
  uint32_t rows, dim, rank;
  // Unweighted RMSNorm epsilon.
  float eps;
} MsgGateParam;

typedef struct {
  // Active rows, channel width, ring capacity, row-0 position, BF16 round flag.
  uint32_t rows, dim, ring_rows, pos0, round;
} SconvParam;

typedef struct {
  // Device address of the state's FP32 ring buffer.
  uint64_t ring;
  // Token position and alignment padding.
  uint32_t pos, pad;
} SconvTarget;

typedef struct {
  // Device addresses of the state's BF16 K and V buffers.
  uint64_t k, v;
  // Token position and ring capacity (0 for global linear KV).
  uint32_t pos, ring_rows;
} KvTarget;

typedef struct {
  // Active rows, head-major Q stride, row-0 pos, ring capacity, flags, page
  // shift, K/V slice byte offsets inside each page and replay global-write
  // suppression flag.
  uint32_t rows, q_stride, pos0, ring_rows, is_global, batched, page_shift,
      k_slice_off, v_slice_off, skip_kv;
} QkvrParam;

typedef struct {
  // Active rows, Q stride, row-0 pos, ring capacity, window, partitions, flag,
  // page shift and K/V slice byte offsets inside each page.
  uint32_t rows, q_stride, pos0, ring_rows, window, nparts, part_stride,
      batched, page_shift, k_slice_off, v_slice_off;
} AttendDecodeParam;

typedef struct {
  // Active query rows, Q stride, row-0 pos, ring capacity, sliding window, page
  // shift and K/V slice byte offsets inside each page.
  uint32_t rows, q_stride, pos0, ring_rows, window, page_shift, k_slice_off,
      v_slice_off;
} AttendPrefillParam;

typedef struct {
  // First source FP8 KV row, row count, page shift and K/V slice byte offsets.
  uint32_t start_row, n_rows, page_shift, k_slice_off, v_slice_off;
} Fp8DequantParam;

typedef struct {
  // Query geometry, global key slab bounds and first/last slab flags.
  uint32_t rows, q_stride, pos0, k_start, k_count, is_first, is_last;
} AttendSlabParam;

typedef struct {
  // Active rows, total experts, top-k count.
  uint32_t rows, experts, topk;
  // Routing weight multiplier.
  float scale;
} RouteParam;

typedef struct {
  // Expert index, first pair index, pair count, padding.
  uint32_t expert, start, count, pad;
} MoeTile;

typedef struct {
  // Device GPU addresses of w13 weights, w13 scales, w2 weights and w2 scales.
  uint64_t w13, s13, w2, s2;
} ExpertRef;

typedef struct {
  // Matrix N, K, total pairs, total tiles.
  uint32_t n, k, npairs, ntiles;
  // Softcap bounds for gate and up.
  float gate_cap, up_cap;
} MoeParam;

typedef struct {
  // Active rows, hidden width, top-k count.
  uint32_t rows, dim, topk;
} MoeCombineParam;

typedef struct {
  // Active rows, unpadded vocabulary size, row stride in floats.
  uint32_t rows, vocab, stride;
  // Logit softcap bound.
  float cap;
} SoftcapParam;

// Deterministic xorshift32 PRNG for reproducible test vectors.
static uint32_t rng_next(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

// Uniform random float in [-1, 1].
static float rng_f32(uint32_t *state) {
  return (float)(rng_next(state) & 0xffffffu) / (float)0x800000u - 1.0f;
}

// Rounds an FP32 value to BF16 ties-to-even as a 16-bit code.
static uint16_t f32_to_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof u);
  return (uint16_t)((u + BF16_HALF + ((u >> BF16_SHIFT) & 1u)) >> BF16_SHIFT);
}

// Decodes a 16-bit BF16 code to FP32.
static float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << BF16_SHIFT;
  float x;
  memcpy(&x, &u, sizeof x);
  return x;
}

// Rounds an FP32 value to BF16 precision in FP32.
static float bf_round(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof u);
  u = (u + BF16_HALF + ((u >> BF16_SHIFT) & 1u)) & BF16_ROUND_MASK;
  memcpy(&x, &u, sizeof x);
  return x;
}

// Decodes an FP8 E4M3FN byte to FP32 (no NaN codes in test weights).
static float e4m3_to_f32(uint8_t b) {
  int sign = (b >> 7) & 1;
  int exp = (b >> 3) & 0xF;
  int mant = b & 0x7;
  float v = exp == 0 ? ldexpf((float)mant / 8.0f, -6)
                     : ldexpf(1.0f + (float)mant / 8.0f, exp - 7);
  return sign ? -v : v;
}

// Decodes a UE8M0 byte to its exact power-of-two FP32 scale.
static float e8m0_to_f32(uint8_t b) {
  return ldexpf(1.0f, (int)b - (int)FP8_EXP_BIAS);
}

// Decodes an IEEE 754 binary16 bit pattern to FP32.
static float fp16_to_f32(uint16_t h) {
  int sign = (h >> 15) & 1;
  int exp = (h >> 10) & 0x1F;
  int mant = h & 0x3FF;
  float v;
  if (exp == 0)
    v = ldexpf((float)mant, -24);
  else if (exp == 31)
    v = mant ? NAN : INFINITY;
  else
    v = ldexpf(1.0f + (float)mant / 1024.0f, exp - 15);
  return sign ? -v : v;
}

// Encodes an FP32 value to a finite IEEE 754 binary16 bit pattern.
static uint16_t f32_to_fp16(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof u);
  uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
  int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
  uint32_t m = mant + 0x1000u + ((mant >> 13) & 1u);
  if (m & 0x800000u) m = 0, exp++;
  if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
  return (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)(m >> 13));
}

// Encodes an FP32 value to finite FP8 E4M3 round-to-nearest-even.
static uint8_t f32_to_e4m3(float v) {
  uint8_t sign = signbit(v) ? 0x80u : 0u;
  float a = fabsf(v);
  if (a > FP8_MAX_VAL) a = FP8_MAX_VAL;
  if (a < 0.015625f) return (uint8_t)(sign | (uint8_t)lrintf(a * 512.0f));
  int e = 0;
  (void)frexpf(a, &e);
  int exp = e - 1;
  uint32_t q = (uint32_t)lrintf(ldexpf(a, 3 - exp));
  uint32_t code = ((uint32_t)(exp + 7) << 3) + (q - 8u);
  if (code > 0x7Eu) code = 0x7Eu;
  return (uint8_t)(sign | code);
}

// Packs one KV head of 128 floats into a packed FP8 E4M3 KV cache row.
static void fp8_kv_pack_head(uint8_t *base, uint32_t slot, uint32_t kvh,
                             const float *src) {
  uint8_t *row = base + (size_t)slot * FP8_KV_ROW_BYTES;
  float amax = 0.0f;
  for (uint32_t d = 0; d < HEAD_DIM; d++) amax = fmaxf(amax, fabsf(src[d]));
  uint16_t hscale = 0;
  float inv = 0.0f;
  if (amax > 0.0f) {
    float s256 = amax * (FP8_SCALE_FACTOR / FP8_MAX_VAL);
    if (s256 < 6.103515625e-5f) s256 = 6.103515625e-5f;
    if (s256 > 65504.0f) s256 = 65504.0f;
    hscale = f32_to_fp16(s256);
    inv = FP8_SCALE_FACTOR / fp16_to_f32(hscale);
  }
  memcpy(row + FP8_KV_SCALES_OFF + (size_t)kvh * 2, &hscale, sizeof hscale);
  for (uint32_t d = 0; d < HEAD_DIM; d++)
    row[(size_t)kvh * HEAD_DIM + d] =
        amax > 0.0f ? f32_to_e4m3(src[d] * inv) : 0u;
}

// Decodes one element from a packed FP8 E4M3 KV cache row.
static float fp8_kv_get(const uint8_t *base, uint32_t slot, uint32_t kvh,
                        uint32_t d) {
  const uint8_t *row = base + (size_t)slot * FP8_KV_ROW_BYTES;
  uint16_t hscale;
  memcpy(&hscale, row + FP8_KV_SCALES_OFF + (size_t)kvh * 2, sizeof hscale);
  float scale = fp16_to_f32(hscale) / FP8_SCALE_FACTOR;
  return e4m3_to_f32(row[(size_t)kvh * HEAD_DIM + d]) * scale;
}

// Logistic sigmoid in FP32.
static float cpu_sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// Softcapped SwiGLU matching Inkling2SoftcappedSwiGLU.
static float cpu_softcapped_swiglu(float gate, float up) {
  float s = cpu_sigm(gate);
  float gc = GATE_CAP * tanhf(gate / GATE_CAP);
  float uc = UP_CAP * tanhf(up / UP_CAP);
  return bf_round(gc * s * uc);
}

// Encodes one kernel dispatch binding `nb` buffers at slots 0..nb-1 and a
// parameter struct at slot `nb`.
static void run_op(GpuCommandBuffer *c, int kernel, const Buf *bufs, int nb,
                   const void *param, size_t pbytes, uint32_t gx, uint32_t gy,
                   uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
  gpu_select_kernel(c, kernel);
  for (int i = 0; i < nb; i++) gpu_bind_buffer(c, i, &bufs[i], 0);
  if (param && pbytes) gpu_copy_bytes(c, nb, param, pbytes);
  gpu_run_kernel(c, gx, gy, gz, tx, ty, tz);
}

// Checks a floating-point max-error threshold and reports the measured error.
static void check_err(const char *label, float err, float tol) {
  char msg[160];
  snprintf(msg, sizeof msg, "%s (max err %.6f < %.6f)", label, err, tol);
  check(err < tol, msg);
}

// Tests ink2_embed_norm (including negative placeholder skip), ink2_rmsnorm,
// ink2_add, and ink2_logit_softcap.
static void test_embed_norm_and_softcap(Gpu *gpu, MemorySlot *slot) {
  int k_embed = gpu_find_kernel(gpu, "ink2_embed_norm");
  int k_norm = gpu_find_kernel(gpu, "ink2_rmsnorm");
  int k_add = gpu_find_kernel(gpu, "ink2_add");
  int k_cap = gpu_find_kernel(gpu, "ink2_logit_softcap");

  uint32_t rng = 0x13579bdfu;
  uint32_t vocab = 32, dim = 256, rows = 4;
  Buf table = gpu_alloc(gpu, slot, (size_t)vocab * dim * sizeof(uint16_t));
  Buf ids = gpu_alloc(gpu, slot, (size_t)rows * sizeof(int));
  Buf w = gpu_alloc(gpu, slot, (size_t)dim * sizeof(float));
  Buf out = gpu_alloc(gpu, slot, (size_t)rows * dim * sizeof(float));
  Buf y = gpu_alloc(gpu, slot, (size_t)rows * dim * sizeof(float));

  uint16_t *tp = (uint16_t *)table.ptr;
  for (uint32_t i = 0; i < vocab * dim; i++)
    tp[i] = f32_to_bf16(rng_f32(&rng) * 1.5f);
  float *wp = (float *)w.ptr;
  for (uint32_t i = 0; i < dim; i++) wp[i] = 0.5f + rng_f32(&rng) * 0.5f;
  int host_ids[4] = {3, -1, 17, 0};
  memcpy(ids.ptr, host_ids, sizeof host_ids);
  // Pre-fill row 1 (placeholder) with a sentinel value that must stay intact.
  float *op = (float *)out.ptr;
  for (uint32_t i = 0; i < rows * dim; i++) op[i] = 7.25f;

  NormParam np = {.dim = dim, .round = 1, .eps = RMS_EPS};
  GpuCommandBuffer cmd = gpu_begin(gpu);
  run_op(&cmd, k_embed, (Buf[]){table, ids, w, out}, 4, &np, sizeof np, rows, 1,
         1, ROW_THREADS, 1, 1);
  run_op(&cmd, k_norm, (Buf[]){out, w, y}, 3, &np, sizeof np, rows, 1, 1,
         ROW_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float max_err = 0.0f;
  for (uint32_t r = 0; r < rows; r++) {
    if (host_ids[r] < 0) {
      for (uint32_t d = 0; d < dim; d++)
        max_err = fmaxf(max_err, fabsf(op[r * dim + d] - 7.25f));
      continue;
    }
    double sq = 0.0;
    for (uint32_t d = 0; d < dim; d++) {
      float v = bf16_to_f32(tp[(uint32_t)host_ids[r] * dim + d]);
      sq += (double)v * v;
    }
    float inv = 1.0f / sqrtf((float)(sq / dim) + RMS_EPS);
    for (uint32_t d = 0; d < dim; d++) {
      float v = bf16_to_f32(tp[(uint32_t)host_ids[r] * dim + d]);
      float ref = bf_round(wp[d] * v * inv);
      max_err = fmaxf(max_err, fabsf(op[r * dim + d] - ref));
    }
  }
  check_err("ink2_embed_norm", max_err, TOL_F32);

  // Check ink2_add and ink2_logit_softcap (leaving padded columns untouched).
  uint32_t stride = 24, unpadded = 19, lrows = 3;
  Buf logits = gpu_alloc(gpu, slot, (size_t)lrows * stride * sizeof(float));
  Buf ref_add = gpu_alloc(gpu, slot, (size_t)rows * dim * sizeof(float));
  float *lp = (float *)logits.ptr;
  float orig_logits[3 * 24];
  for (uint32_t i = 0; i < lrows * stride; i++) {
    orig_logits[i] = rng_f32(&rng) * 45.0f;
    lp[i] = orig_logits[i];
  }
  uint32_t count_round[2] = {rows * dim, 1};
  SoftcapParam sp = {
      .rows = lrows, .vocab = unpadded, .stride = stride, .cap = LOGIT_CAP};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_add, (Buf[]){out, y, ref_add}, 3, count_round,
         sizeof count_round, (rows * dim + ELEM_THREADS - 1) / ELEM_THREADS, 1,
         1, ELEM_THREADS, 1, 1);
  run_op(&cmd, k_cap, (Buf[]){logits}, 1, &sp, sizeof sp, (unpadded + 15) / 16,
         lrows, 1, 16, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float add_err = 0.0f;
  const float *yp = (const float *)y.ptr, *ap = (const float *)ref_add.ptr;
  for (uint32_t i = 0; i < rows * dim; i++)
    add_err = fmaxf(add_err, fabsf(ap[i] - bf_round(op[i] + yp[i])));
  check_err("ink2_add", add_err, TOL_F32);

  float cap_err = 0.0f;
  for (uint32_t r = 0; r < lrows; r++) {
    for (uint32_t c = 0; c < stride; c++) {
      float x0 = orig_logits[r * stride + c];
      float ref = c < unpadded ? LOGIT_CAP * tanhf(x0 / LOGIT_CAP) : x0;
      cap_err = fmaxf(cap_err, fabsf(lp[r * stride + c] - ref));
    }
  }
  check_err("ink2_logit_softcap", cap_err, TOL_F32);

  gpu_free(&table);
  gpu_free(&ids);
  gpu_free(&w);
  gpu_free(&out);
  gpu_free(&y);
  gpu_free(&logits);
  gpu_free(&ref_add);
}

// Tests ink2_attn_res for 4 queries and ink2_msg_cat_norm +
// ink2_msg_gate_apply.
static void test_attn_res_and_msg_gate(Gpu *gpu, MemorySlot *slot) {
  int k_res = gpu_find_kernel(gpu, "ink2_attn_res");
  int k_cat = gpu_find_kernel(gpu, "ink2_msg_cat_norm");
  int k_apply = gpu_find_kernel(gpu, "ink2_msg_gate_apply");

  uint32_t rng = 0x2468ace1u;
  uint32_t rows = 5, dim = 512, nblocks = 3, nqueries = 4, rank = 64;
  Buf blocks =
      gpu_alloc(gpu, slot, (size_t)nblocks * rows * dim * sizeof(float));
  Buf partial = gpu_alloc(gpu, slot, (size_t)rows * dim * sizeof(float));
  Buf queries = gpu_alloc(gpu, slot, (size_t)nqueries * dim * sizeof(float));
  Buf out = gpu_alloc(gpu, slot, (size_t)nqueries * rows * dim * sizeof(float));

  float *bp = (float *)blocks.ptr, *pp = (float *)partial.ptr,
        *qp = (float *)queries.ptr, *op = (float *)out.ptr;
  for (uint32_t i = 0; i < nblocks * rows * dim; i++)
    bp[i] = rng_f32(&rng) * 2.0f;
  for (uint32_t i = 0; i < rows * dim; i++) pp[i] = rng_f32(&rng) * 2.0f;
  for (uint32_t i = 0; i < nqueries * dim; i++) qp[i] = rng_f32(&rng) * 1.5f;

  AttnResParam rp = {.rows = rows,
                     .block_stride = rows,
                     .dim = dim,
                     .nblocks = nblocks,
                     .nqueries = nqueries,
                     .out_row_stride = rows,
                     .eps = RMS_EPS};
  GpuCommandBuffer cmd = gpu_begin(gpu);
  run_op(&cmd, k_res, (Buf[]){blocks, partial, queries, out}, 4, &rp, sizeof rp,
         rows, 1, 1, ROW_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float max_err = 0.0f;
  float inv_sqrt_d = 1.0f / sqrtf((float)dim);
  uint32_t total = nblocks + 1;
  float *normed = xmalloc((size_t)total * dim * sizeof(float));
  for (uint32_t r = 0; r < rows; r++) {
    for (uint32_t b = 0; b < total; b++) {
      const float *src = b < nblocks ? bp + (b * rows + r) * dim : pp + r * dim;
      double sq = 0.0;
      for (uint32_t d = 0; d < dim; d++) sq += (double)src[d] * src[d];
      float inv = 1.0f / sqrtf((float)(sq / dim) + RMS_EPS);
      for (uint32_t d = 0; d < dim; d++) normed[b * dim + d] = src[d] * inv;
    }
    for (uint32_t q = 0; q < nqueries; q++) {
      float sc[5], mx = -INFINITY, sum = 0.0f;
      for (uint32_t b = 0; b < total; b++) {
        double dotv = 0.0;
        for (uint32_t d = 0; d < dim; d++)
          dotv += (double)qp[q * dim + d] * normed[b * dim + d];
        sc[b] = (float)dotv * inv_sqrt_d;
        mx = fmaxf(mx, sc[b]);
      }
      for (uint32_t b = 0; b < total; b++) {
        sc[b] = expf(sc[b] - mx);
        sum += sc[b];
      }
      for (uint32_t d = 0; d < dim; d++) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < total; b++)
          acc += (sc[b] / sum) * normed[b * dim + d];
        max_err = fmaxf(max_err, fabsf(op[(q * rows + r) * dim + d] - acc));
      }
    }
  }
  free(normed);
  check_err("ink2_attn_res", max_err, TOL_F32);

  // Test message gate: cat_norm + ink2_msg_gate_apply.
  Buf h = gpu_alloc(gpu, slot, (size_t)rows * dim * sizeof(float));
  Buf m = gpu_alloc(gpu, slot, (size_t)rows * dim * sizeof(float));
  Buf cat = gpu_alloc(gpu, slot, (size_t)rows * 2 * dim * sizeof(float));
  Buf g = gpu_alloc(gpu, slot, (size_t)rows * rank * sizeof(float));
  Buf fw = gpu_alloc(gpu, slot, (size_t)dim * rank * sizeof(uint16_t));
  Buf gw = gpu_alloc(gpu, slot, (size_t)dim * rank * sizeof(uint16_t));
  Buf mixed = gpu_alloc(gpu, slot, (size_t)rows * dim * sizeof(float));

  float *hp = (float *)h.ptr, *mp = (float *)m.ptr, *gp = (float *)g.ptr;
  uint16_t *fwp = (uint16_t *)fw.ptr, *gwp = (uint16_t *)gw.ptr;
  for (uint32_t i = 0; i < rows * dim; i++) {
    hp[i] = rng_f32(&rng) * 2.0f;
    mp[i] = rng_f32(&rng) * 2.0f;
  }
  for (uint32_t i = 0; i < rows * rank; i++) gp[i] = rng_f32(&rng) * 0.5f;
  for (uint32_t i = 0; i < dim * rank; i++) {
    fwp[i] = f32_to_bf16(rng_f32(&rng) * 0.25f);
    gwp[i] = f32_to_bf16(rng_f32(&rng) * 0.25f);
  }

  MsgGateParam mgp = {.rows = rows, .dim = dim, .rank = rank, .eps = RMS_EPS};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_cat, (Buf[]){h, m, cat}, 3, &mgp, sizeof mgp, rows, 1, 1,
         ROW_THREADS, 1, 1);
  run_op(&cmd, k_apply, (Buf[]){h, m, g, fw, gw, mixed}, 6, &mgp, sizeof mgp,
         (dim + MV_ROWS_PER_TG - 1) / MV_ROWS_PER_TG, (rows + 7) / 8, 1,
         ROW_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float cat_err = 0.0f, gate_err = 0.0f;
  const float *cp = (const float *)cat.ptr, *xp = (const float *)mixed.ptr;
  for (uint32_t r = 0; r < rows; r++) {
    double sqh = 0.0, sqm = 0.0;
    for (uint32_t d = 0; d < dim; d++) {
      sqh += (double)hp[r * dim + d] * hp[r * dim + d];
      sqm += (double)mp[r * dim + d] * mp[r * dim + d];
    }
    float ih = 1.0f / sqrtf((float)(sqh / dim) + RMS_EPS);
    float im = 1.0f / sqrtf((float)(sqm / dim) + RMS_EPS);
    for (uint32_t d = 0; d < dim; d++) {
      cat_err = fmaxf(
          cat_err, fabsf(cp[r * 2 * dim + d] - bf_round(hp[r * dim + d] * ih)));
      cat_err = fmaxf(cat_err, fabsf(cp[r * 2 * dim + dim + d] -
                                     bf_round(mp[r * dim + d] * im)));
      float df = 0.0f, dg = 0.0f;
      for (uint32_t j = 0; j < rank; j++) {
        df += bf16_to_f32(fwp[d * rank + j]) * gp[r * rank + j];
        dg += bf16_to_f32(gwp[d * rank + j]) * gp[r * rank + j];
      }
      float ref =
          (1.0f - tanhf(df)) * hp[r * dim + d] + tanhf(dg) * mp[r * dim + d];
      gate_err = fmaxf(gate_err, fabsf(xp[r * dim + d] - ref));
    }
  }
  check_err("ink2_msg_cat_norm", cat_err, TOL_F32);
  check_err("ink2_msg_gate_apply", gate_err, TOL_F32);

  gpu_free(&blocks);
  gpu_free(&partial);
  gpu_free(&queries);
  gpu_free(&out);
  gpu_free(&h);
  gpu_free(&m);
  gpu_free(&cat);
  gpu_free(&g);
  gpu_free(&fw);
  gpu_free(&gw);
  gpu_free(&mixed);
}

// Tests static and dynamic short convolutions across chunk boundaries, ring
// wrap-around, and batched multi-state execution.
static void test_short_convs(Gpu *gpu, MemorySlot *slot) {
  int k_st = gpu_find_kernel(gpu, "ink2_sconv_static");
  int k_stb = gpu_find_kernel(gpu, "ink2_sconv_static_batched");
  int k_dy = gpu_find_kernel(gpu, "ink2_sconv_dynamic");
  int k_dyb = gpu_find_kernel(gpu, "ink2_sconv_dynamic_batched");
  int k_save = gpu_find_kernel(gpu, "ink2_sconv_ring_save");

  uint32_t rng = 0x31415926u;
  uint32_t total = 25, dim = KV_DIM, ring_rows = 7;
  uint32_t chunk1 = 10, chunk2 = 14, chunk3 = 1;

  Buf x_all = gpu_alloc(gpu, slot, (size_t)total * dim * sizeof(float));
  Buf ring = gpu_alloc(gpu, slot, (size_t)ring_rows * dim * sizeof(float));
  Buf w_st = gpu_alloc(gpu, slot, (size_t)dim * SCONV_K * sizeof(float));
  Buf w_dy_st = gpu_alloc(gpu, slot, (size_t)SCONV_K * dim * sizeof(float));
  Buf dyn_all =
      gpu_alloc(gpu, slot, (size_t)total * KV_HEADS * SCONV_K * sizeof(float));
  Buf y_st = gpu_alloc(gpu, slot, (size_t)total * dim * sizeof(float));
  Buf y_dy = gpu_alloc(gpu, slot, (size_t)total * dim * sizeof(float));

  float *xp = (float *)x_all.ptr, *wsp = (float *)w_st.ptr,
        *wdsp = (float *)w_dy_st.ptr, *dwp = (float *)dyn_all.ptr;
  for (uint32_t i = 0; i < total * dim; i++) xp[i] = rng_f32(&rng);
  for (uint32_t i = 0; i < dim * SCONV_K; i++) wsp[i] = rng_f32(&rng) * 0.5f;
  for (uint32_t i = 0; i < SCONV_K * dim; i++) wdsp[i] = rng_f32(&rng) * 0.5f;
  for (uint32_t i = 0; i < total * KV_HEADS * SCONV_K; i++)
    dwp[i] = rng_f32(&rng) * 0.5f;
  memset(ring.ptr, 0, ring.size);

  // Run static sconv in three chunks (10, 14, 1) exercising ring wrap-around.
  uint32_t starts[3] = {0, chunk1, chunk1 + chunk2};
  uint32_t lens[3] = {chunk1, chunk2, chunk3};
  GpuCommandBuffer cmd = gpu_begin(gpu);
  for (int ci = 0; ci < 3; ci++) {
    size_t xoff = (size_t)starts[ci] * dim * sizeof(float);
    SconvParam sp = {.rows = lens[ci],
                     .dim = dim,
                     .ring_rows = ring_rows,
                     .pos0 = starts[ci],
                     .round = 0};
    gpu_select_kernel(&cmd, k_st);
    gpu_bind_buffer(&cmd, 0, &x_all, xoff);
    gpu_bind_buffer(&cmd, 1, &ring, 0);
    gpu_bind_buffer(&cmd, 2, &w_st, 0);
    gpu_bind_buffer(&cmd, 3, &y_st, xoff);
    gpu_copy_bytes(&cmd, 4, &sp, sizeof sp);
    gpu_run_kernel(&cmd, (dim + 63) / 64, lens[ci], 1, 64, 1, 1);

    uint32_t keep = lens[ci] < ring_rows ? lens[ci] : ring_rows;
    gpu_select_kernel(&cmd, k_save);
    gpu_bind_buffer(&cmd, 0, &x_all, xoff);
    gpu_bind_buffer(&cmd, 1, &ring, 0);
    gpu_copy_bytes(&cmd, 2, &sp, sizeof sp);
    gpu_run_kernel(&cmd, (dim + 63) / 64, keep, 1, 64, 1, 1);
  }
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float st_err = 0.0f;
  const float *ysp = (const float *)y_st.ptr;
  for (uint32_t t = 0; t < total; t++) {
    for (uint32_t c = 0; c < dim; c++) {
      float sum = 0.0f;
      for (uint32_t lag = 0; lag < SCONV_K; lag++) {
        if (t < lag) continue;
        sum += wsp[c * SCONV_K + (SCONV_K - 1 - lag)] * xp[(t - lag) * dim + c];
      }
      float ref = (sum + xp[t * dim + c]) * STATIC_SCONV_SCALE;
      st_err = fmaxf(st_err, fabsf(ysp[t * dim + c] - ref));
    }
  }
  check_err("ink2_sconv_static", st_err, TOL_F32);

  // Run dynamic sconv in three chunks exercising ring wrap-around.
  memset(ring.ptr, 0, ring.size);
  cmd = gpu_begin(gpu);
  for (int ci = 0; ci < 3; ci++) {
    size_t xoff = (size_t)starts[ci] * dim * sizeof(float);
    size_t doff = (size_t)starts[ci] * KV_HEADS * SCONV_K * sizeof(float);
    SconvParam sp = {.rows = lens[ci],
                     .dim = dim,
                     .ring_rows = ring_rows,
                     .pos0 = starts[ci],
                     .round = 1};
    gpu_select_kernel(&cmd, k_dy);
    gpu_bind_buffer(&cmd, 0, &x_all, xoff);
    gpu_bind_buffer(&cmd, 1, &ring, 0);
    gpu_bind_buffer(&cmd, 2, &w_dy_st, 0);
    gpu_bind_buffer(&cmd, 3, &dyn_all, doff);
    gpu_bind_buffer(&cmd, 4, &y_dy, xoff);
    gpu_copy_bytes(&cmd, 5, &sp, sizeof sp);
    gpu_run_kernel(&cmd, (dim + 63) / 64, lens[ci], 1, 64, 1, 1);

    uint32_t keep = lens[ci] < ring_rows ? lens[ci] : ring_rows;
    gpu_select_kernel(&cmd, k_save);
    gpu_bind_buffer(&cmd, 0, &x_all, xoff);
    gpu_bind_buffer(&cmd, 1, &ring, 0);
    gpu_copy_bytes(&cmd, 2, &sp, sizeof sp);
    gpu_run_kernel(&cmd, (dim + 63) / 64, keep, 1, 64, 1, 1);
  }
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float dy_err = 0.0f;
  const float *ydp = (const float *)y_dy.ptr;
  for (uint32_t t = 0; t < total; t++) {
    for (uint32_t c = 0; c < dim; c++) {
      uint32_t h = c / HEAD_DIM;
      float sum = 0.0f;
      for (uint32_t lag = 0; lag < SCONV_K; lag++) {
        if (t < lag) continue;
        float w = wdsp[lag * dim + c] + dwp[(t * KV_HEADS + h) * SCONV_K + lag];
        sum += w * xp[(t - lag) * dim + c];
      }
      float ref = bf_round((sum + xp[t * dim + c]) * DYNAMIC_SCONV_SCALE);
      dy_err = fmaxf(dy_err, fabsf(ydp[t * dim + c] - ref));
    }
  }
  check_err("ink2_sconv_dynamic", dy_err, TOL_F32);

  // Test batched static and dynamic sconv on 2 resident states at pos 0..4.
  Buf r0 = gpu_alloc(gpu, slot, (size_t)ring_rows * dim * sizeof(float));
  Buf r1 = gpu_alloc(gpu, slot, (size_t)ring_rows * dim * sizeof(float));
  gpu_set_resident(&r0, 1);
  gpu_set_resident(&r1, 1);
  gpu_commit_residency(gpu);

  Buf tgt = gpu_alloc(gpu, slot, 2 * sizeof(SconvTarget));
  Buf xb = gpu_alloc(gpu, slot, 2 * (size_t)dim * sizeof(float));
  Buf db = gpu_alloc(gpu, slot, 2 * (size_t)KV_HEADS * SCONV_K * sizeof(float));
  Buf yb = gpu_alloc(gpu, slot, 2 * (size_t)dim * sizeof(float));
  memset(r0.ptr, 0, r0.size);
  memset(r1.ptr, 0, r1.size);

  SconvTarget *tp = (SconvTarget *)tgt.ptr;
  tp[0] = (SconvTarget){.ring = r0.address, .pos = 0, .pad = 0};
  tp[1] = (SconvTarget){.ring = r1.address, .pos = 0, .pad = 0};
  float bat_err = 0.0f;
  for (uint32_t step = 0; step < 5; step++) {
    tp[0].pos = step;
    tp[1].pos = step;
    memcpy(xb.ptr, xp + step * dim, dim * sizeof(float));
    memcpy((float *)xb.ptr + dim, xp + (step + 5) * dim, dim * sizeof(float));
    SconvParam sp = {
        .rows = 2, .dim = dim, .ring_rows = ring_rows, .pos0 = 0, .round = 0};
    cmd = gpu_begin(gpu);
    run_op(&cmd, k_stb, (Buf[]){xb, tgt, w_st, yb}, 4, &sp, sizeof sp,
           (dim + 63) / 64, 2, 1, 64, 1, 1);
    gpu_commit(&cmd);
    gpu_sync(gpu);
    const float *ybp = (const float *)yb.ptr;
    for (uint32_t c = 0; c < dim; c++)
      bat_err = fmaxf(bat_err, fabsf(ybp[c] - ysp[step * dim + c]));
  }
  check_err("ink2_sconv_static_batched", bat_err, TOL_F32);

  memset(r0.ptr, 0, r0.size);
  memset(r1.ptr, 0, r1.size);
  float bat_dy_err = 0.0f;
  for (uint32_t step = 0; step < 5; step++) {
    tp[0].pos = step;
    tp[1].pos = step;
    memcpy(xb.ptr, xp + step * dim, dim * sizeof(float));
    memcpy((float *)xb.ptr + dim, xp + (step + 5) * dim, dim * sizeof(float));
    memcpy(db.ptr, dwp + step * KV_HEADS * SCONV_K,
           KV_HEADS * SCONV_K * sizeof(float));
    memcpy((float *)db.ptr + KV_HEADS * SCONV_K,
           dwp + (step + 5) * KV_HEADS * SCONV_K,
           KV_HEADS * SCONV_K * sizeof(float));
    SconvParam sp = {
        .rows = 2, .dim = dim, .ring_rows = ring_rows, .pos0 = 0, .round = 1};
    cmd = gpu_begin(gpu);
    run_op(&cmd, k_dyb, (Buf[]){xb, tgt, w_dy_st, db, yb}, 5, &sp, sizeof sp,
           (dim + 63) / 64, 2, 1, 64, 1, 1);
    gpu_commit(&cmd);
    gpu_sync(gpu);
    const float *ybp = (const float *)yb.ptr;
    for (uint32_t c = 0; c < dim; c++)
      bat_dy_err = fmaxf(bat_dy_err, fabsf(ybp[c] - ydp[step * dim + c]));
  }
  check_err("ink2_sconv_dynamic_batched", bat_dy_err, TOL_F32);

  gpu_free(&x_all);
  gpu_free(&ring);
  gpu_free(&w_st);
  gpu_free(&w_dy_st);
  gpu_free(&dyn_all);
  gpu_free(&y_st);
  gpu_free(&y_dy);
  gpu_free(&r0);
  gpu_free(&r1);
  gpu_free(&tgt);
  gpu_free(&xb);
  gpu_free(&db);
  gpu_free(&yb);
}

// Tests ink2_qkvr_prep, ink2_attend_part_rel + ink2_attend_combine, and
// ink2_attend_prefill_rel on both global (with log scaling tau) and sliding
// window (with ring wrap-around) attention.
static void test_attention(Gpu *gpu, MemorySlot *slot) {
  int k_prep = gpu_find_kernel(gpu, "ink2_qkvr_prep");
  int k_part = gpu_find_kernel(gpu, "ink2_attend_part_rel");
  int k_comb = gpu_find_kernel(gpu, "ink2_attend_combine");
  int k_pref = gpu_find_kernel(gpu, "ink2_attend_prefill_rel");

  uint32_t rng = 0x55aa55aau;
  uint32_t past = 70, qrows = 73, total = past + qrows;
  uint32_t q_stride = ((qrows + Q_PAD - 1) / Q_PAD) * Q_PAD;
  uint32_t nparts = 4;

  Buf q_in = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf k_in = gpu_alloc(gpu, slot, (size_t)qrows * KV_DIM * sizeof(float));
  Buf v_in = gpu_alloc(gpu, slot, (size_t)qrows * KV_DIM * sizeof(float));
  Buf r_in =
      gpu_alloc(gpu, slot, (size_t)qrows * HEADS * D_REL * sizeof(float));
  Buf q_sc = gpu_alloc(gpu, slot, (size_t)Q_DIM * sizeof(float));
  Buf r_sc = gpu_alloc(gpu, slot, (size_t)HEADS * D_REL * sizeof(float));
  Buf rel_proj_t =
      gpu_alloc(gpu, slot, (size_t)REL_EXTENT * D_REL * sizeof(uint16_t));
  Buf q_hm = gpu_alloc(gpu, slot,
                       (size_t)HEADS * q_stride * HEAD_DIM * sizeof(uint16_t));
  Buf k_cache = gpu_alloc(gpu, slot, (size_t)total * KV_DIM * sizeof(uint16_t));
  Buf v_cache = gpu_alloc(gpu, slot, (size_t)total * KV_DIM * sizeof(uint16_t));
  Buf r_out =
      gpu_alloc(gpu, slot, (size_t)qrows * HEADS * D_REL * sizeof(float));
  Buf sink = gpu_alloc(gpu, slot, (size_t)qrows * HEADS * sizeof(float));
  Buf gate = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf part = gpu_alloc(
      gpu, slot, (size_t)qrows * HEADS * nparts * PART_FLOATS * sizeof(float));
  Buf out_dec = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf out_pref = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf dummy_tgt = gpu_alloc(gpu, slot, sizeof(KvTarget));

  float *qip = (float *)q_in.ptr, *kip = (float *)k_in.ptr,
        *vip = (float *)v_in.ptr, *rip = (float *)r_in.ptr;
  float *qsp = (float *)q_sc.ptr, *rsp = (float *)r_sc.ptr,
        *skp = (float *)sink.ptr, *gtp = (float *)gate.ptr;
  uint16_t *rpp = (uint16_t *)rel_proj_t.ptr, *kcp = (uint16_t *)k_cache.ptr,
           *vcp = (uint16_t *)v_cache.ptr;

  // Fill large values to exercise both L2 clip saturation and non-saturation.
  for (uint32_t i = 0; i < qrows * Q_DIM; i++) qip[i] = rng_f32(&rng) * 4.0f;
  for (uint32_t i = 0; i < qrows * KV_DIM; i++) {
    kip[i] = rng_f32(&rng) * 4.0f;
    vip[i] = rng_f32(&rng) * 2.0f;
  }
  for (uint32_t i = 0; i < qrows * HEADS * D_REL; i++)
    rip[i] = rng_f32(&rng) * 3.0f;
  for (uint32_t i = 0; i < Q_DIM; i++) qsp[i] = 0.5f + rng_f32(&rng) * 0.5f;
  for (uint32_t i = 0; i < HEADS * D_REL; i++)
    rsp[i] = 0.5f + rng_f32(&rng) * 0.5f;
  for (uint32_t k = 0; k < D_REL; k++)
    for (uint32_t d = 0; d < REL_EXTENT; d++)
      rpp[d * D_REL + k] = f32_to_bf16(rng_f32(&rng) * 0.2f);
  for (uint32_t i = 0; i < past * KV_DIM; i++) {
    kcp[i] = f32_to_bf16(rng_f32(&rng) * 1.2f);
    vcp[i] = f32_to_bf16(rng_f32(&rng) * 1.2f);
  }
  for (uint32_t i = 0; i < qrows * HEADS; i++) skp[i] = rng_f32(&rng) * 2.0f;
  for (uint32_t i = 0; i < qrows * Q_DIM; i++) gtp[i] = rng_f32(&rng) * 2.0f;
  memset(q_hm.ptr, 0, q_hm.size);

  QkvrParam qp = {.rows = qrows,
                  .q_stride = q_stride,
                  .pos0 = past,
                  .ring_rows = 0,
                  .is_global = 1,
                  .batched = 0};
  AttendDecodeParam adp = {.rows = qrows,
                           .q_stride = q_stride,
                           .pos0 = past,
                           .ring_rows = 0,
                           .window = 0,
                           .nparts = nparts,
                           .part_stride = nparts,
                           .batched = 0};
  AttendPrefillParam app = {.rows = qrows,
                            .q_stride = q_stride,
                            .pos0 = past,
                            .ring_rows = 0,
                            .window = 0};

  GpuCommandBuffer cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, k_cache, v_cache,
                 r_out, dummy_tgt},
         11, &qp, sizeof qp, QKVR_HEADS, qrows, 1, QKVR_THREADS, 1, 1);
  run_op(&cmd, k_part,
         (Buf[]){q_hm, k_cache, v_cache, r_out, rel_proj_t, dummy_tgt, part}, 7,
         &adp, sizeof adp, KV_HEADS, nparts, qrows, DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_dec}, 4, &adp, sizeof adp,
         HEADS, qrows, 1, COMBINE_THREADS, 1, 1);
  run_op(
      &cmd, k_pref,
      (Buf[]){q_hm, k_cache, v_cache, r_out, rel_proj_t, sink, gate, out_pref},
      8, &app, sizeof app,
      ((qrows + PREFILL_Q_GROUP - 1) / PREFILL_Q_GROUP) * HEADS, 1, 1,
      PREFILL_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float scale = 1.0f / sqrtf((float)HEAD_DIM);
  float dec_err = 0.0f, pref_err = 0.0f, prep_err = 0.0f;
  const uint16_t *qhmp = (const uint16_t *)q_hm.ptr;
  const float *rop = (const float *)r_out.ptr,
              *odp = (const float *)out_dec.ptr,
              *opp = (const float *)out_pref.ptr;

  for (uint32_t r = 0; r < qrows; r++) {
    uint32_t pos = past + r;
    float tau =
        1.0f + LOG_ALPHA * logf(fmaxf((float)(pos + 1) / LOG_FLOOR, 1.0f));
    for (uint32_t h = 0; h < HEADS; h++) {
      double sq = 0.0;
      float tmp[HEAD_DIM];
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        tmp[d] = qip[r * Q_DIM + h * HEAD_DIM + d] * qsp[h * HEAD_DIM + d];
        sq += (double)tmp[d] * tmp[d];
      }
      float s = fminf(QK_CLIP / (sqrtf((float)sq) + CLIP_EPS), 1.0f);
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        float ref = bf_round(bf_round(tmp[d] * s) * tau);
        float got = bf16_to_f32(qhmp[(h * q_stride + r) * HEAD_DIM + d]);
        prep_err = fmaxf(prep_err, fabsf(got - ref));
      }
      double rsq = 0.0;
      float rtmp[D_REL];
      for (uint32_t d = 0; d < D_REL; d++) {
        rtmp[d] = rip[(r * HEADS + h) * D_REL + d] * rsp[h * D_REL + d];
        rsq += (double)rtmp[d] * rtmp[d];
      }
      float rs = fminf(REL_CLIP / (sqrtf((float)rsq) + CLIP_EPS), 1.0f);
      for (uint32_t d = 0; d < D_REL; d++) {
        float ref = bf_round(bf_round(rtmp[d] * rs) * tau);
        prep_err =
            fmaxf(prep_err, fabsf(rop[(r * HEADS + h) * D_REL + d] - ref));
      }
    }
  }
  check_err("ink2_qkvr_prep", prep_err, TOL_F32);

  for (uint32_t r = 0; r < qrows; r++) {
    uint32_t qpos = past + r;
    for (uint32_t h = 0; h < HEADS; h++) {
      uint32_t kvh = h / GQA;
      float sc[160], mx = skp[r * HEADS + h];
      for (uint32_t j = 0; j <= qpos; j++) {
        double dotv = 0.0;
        for (uint32_t d = 0; d < HEAD_DIM; d++) {
          float qv = bf16_to_f32(qhmp[(h * q_stride + r) * HEAD_DIM + d]);
          float kv = bf16_to_f32(kcp[j * KV_DIM + kvh * HEAD_DIM + d]);
          dotv += (double)qv * kv;
        }
        float val = (float)dotv * scale;
        uint32_t dist = qpos - j;
        if (dist < REL_EXTENT) {
          float rb = 0.0f;
          for (uint32_t k = 0; k < D_REL; k++)
            rb += rop[(r * HEADS + h) * D_REL + k] *
                  bf16_to_f32(rpp[dist * D_REL + k]);
          val += rb;
        }
        sc[j] = val;
        mx = fmaxf(mx, val);
      }
      float denom = expf(skp[r * HEADS + h] - mx);
      for (uint32_t j = 0; j <= qpos; j++) {
        sc[j] = expf(sc[j] - mx);
        denom += sc[j];
      }
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        float acc = 0.0f;
        for (uint32_t j = 0; j <= qpos; j++)
          acc += sc[j] * bf16_to_f32(vcp[j * KV_DIM + kvh * HEAD_DIM + d]);
        float v = bf_round(acc / denom);
        float g = gtp[r * Q_DIM + h * HEAD_DIM + d];
        float ref = bf_round(v * cpu_sigm(g));
        uint32_t idx = r * Q_DIM + h * HEAD_DIM + d;
        dec_err = fmaxf(dec_err, fabsf(odp[idx] - ref));
        pref_err = fmaxf(pref_err, fabsf(opp[idx] - ref));
      }
    }
  }
  check_err("ink2_attend_decode global", dec_err, TOL_ATTN);
  check_err("ink2_attend_prefill global", pref_err, TOL_ATTN);

  // Test sliding window with multi-tile ring wrap-around and NaN in unused
  // ring slots (pos0 = 1130, ring = 1120, rows = 73).
  uint32_t ring_rows = WINDOW + 96, sw_pos0 = 1130, sw_rows = 73;
  uint32_t sw_qstride = ((sw_rows + Q_PAD - 1) / Q_PAD) * Q_PAD;
  Buf sw_k =
      gpu_alloc(gpu, slot, (size_t)ring_rows * KV_DIM * sizeof(uint16_t));
  Buf sw_v =
      gpu_alloc(gpu, slot, (size_t)ring_rows * KV_DIM * sizeof(uint16_t));
  uint16_t *swkp = (uint16_t *)sw_k.ptr, *swvp = (uint16_t *)sw_v.ptr;
  for (uint32_t i = 0; i < ring_rows * KV_DIM; i++) {
    swkp[i] = f32_to_bf16(rng_f32(&rng) * 0.8f);
    swvp[i] = f32_to_bf16(rng_f32(&rng) * 0.8f);
  }
  // Fill unused ring slots (83..106) with BF16 NaN to prove tail clamping.
  uint32_t unused_lo = (sw_pos0 + sw_rows) % ring_rows;
  uint32_t unused_hi = (sw_pos0 + 1 - WINDOW) % ring_rows;
  for (uint32_t sl = unused_lo; sl < unused_hi; sl++) {
    for (uint32_t c = 0; c < KV_DIM; c++) {
      swkp[sl * KV_DIM + c] = 0x7FC0u;
      swvp[sl * KV_DIM + c] = 0x7FC0u;
    }
  }
  QkvrParam sw_qp = {.rows = sw_rows,
                     .q_stride = sw_qstride,
                     .pos0 = sw_pos0,
                     .ring_rows = ring_rows,
                     .is_global = 0,
                     .batched = 0};
  AttendDecodeParam sw_adp = {.rows = sw_rows,
                              .q_stride = sw_qstride,
                              .pos0 = sw_pos0,
                              .ring_rows = ring_rows,
                              .window = WINDOW,
                              .nparts = nparts,
                              .part_stride = nparts,
                              .batched = 0};
  AttendPrefillParam sw_app = {.rows = sw_rows,
                               .q_stride = sw_qstride,
                               .pos0 = sw_pos0,
                               .ring_rows = ring_rows,
                               .window = WINDOW};

  cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, sw_k, sw_v, r_out,
                 dummy_tgt},
         11, &sw_qp, sizeof sw_qp, QKVR_HEADS, sw_rows, 1, QKVR_THREADS, 1, 1);
  run_op(&cmd, k_part,
         (Buf[]){q_hm, sw_k, sw_v, r_out, rel_proj_t, dummy_tgt, part}, 7,
         &sw_adp, sizeof sw_adp, KV_HEADS, nparts, sw_rows, DECODE_THREADS, 1,
         1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_dec}, 4, &sw_adp,
         sizeof sw_adp, HEADS, sw_rows, 1, COMBINE_THREADS, 1, 1);
  run_op(&cmd, k_pref,
         (Buf[]){q_hm, sw_k, sw_v, r_out, rel_proj_t, sink, gate, out_pref}, 8,
         &sw_app, sizeof sw_app,
         ((sw_rows + PREFILL_Q_GROUP - 1) / PREFILL_Q_GROUP) * HEADS, 1, 1,
         PREFILL_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float sw_diff = 0.0f;
  for (uint32_t i = 0; i < sw_rows * Q_DIM; i++)
    sw_diff = fmaxf(sw_diff, fabsf(odp[i] - opp[i]));
  check_err("sliding decode vs prefill (ring wrap)", sw_diff, TOL_ATTN);

  float sw_cpu_err = 0.0f;
  uint32_t cr = sw_rows - 1, ch = 7, ckvh = ch / GQA, cqpos = sw_pos0 + cr;
  uint32_t klo = cqpos + 1 - WINDOW;
  float sw_sc[WINDOW], sw_mx = skp[cr * HEADS + ch];
  for (uint32_t j = klo; j <= cqpos; j++) {
    uint32_t sl = j % ring_rows;
    double dotv = 0.0;
    for (uint32_t d = 0; d < HEAD_DIM; d++) {
      float qv = bf16_to_f32(qhmp[(ch * sw_qstride + cr) * HEAD_DIM + d]);
      float kv = bf16_to_f32(swkp[sl * KV_DIM + ckvh * HEAD_DIM + d]);
      dotv += (double)qv * kv;
    }
    float val = (float)dotv * scale;
    uint32_t dist = cqpos - j;
    for (uint32_t k = 0; k < D_REL; k++)
      val += rop[(cr * HEADS + ch) * D_REL + k] *
             bf16_to_f32(rpp[dist * D_REL + k]);
    sw_sc[j - klo] = val;
    sw_mx = fmaxf(sw_mx, val);
  }
  float sw_den = expf(skp[cr * HEADS + ch] - sw_mx);
  for (uint32_t j = 0; j < WINDOW; j++) {
    sw_sc[j] = expf(sw_sc[j] - sw_mx);
    sw_den += sw_sc[j];
  }
  for (uint32_t d = 0; d < HEAD_DIM; d++) {
    float acc = 0.0f;
    for (uint32_t j = klo; j <= cqpos; j++) {
      uint32_t sl = j % ring_rows;
      acc +=
          sw_sc[j - klo] * bf16_to_f32(swvp[sl * KV_DIM + ckvh * HEAD_DIM + d]);
    }
    float ref = bf_round(bf_round(acc / sw_den) *
                         cpu_sigm(gtp[cr * Q_DIM + ch * HEAD_DIM + d]));
    sw_cpu_err =
        fmaxf(sw_cpu_err, fabsf(odp[cr * Q_DIM + ch * HEAD_DIM + d] - ref));
  }
  check_err("sliding wrapped CPU ref", sw_cpu_err, TOL_ATTN);

  // Verify global log scaling tau > 1 at pos = 16384.
  QkvrParam hi_qp = {.rows = 1,
                     .q_stride = Q_PAD,
                     .pos0 = 16384,
                     .ring_rows = ring_rows,
                     .is_global = 1,
                     .batched = 0};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, sw_k, sw_v, r_out,
                 dummy_tgt},
         11, &hi_qp, sizeof hi_qp, QKVR_HEADS, 1, 1, QKVR_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float tau_hi = 1.0f + LOG_ALPHA * logf(16385.0f / LOG_FLOOR);
  float hi_err = 0.0f;
  for (uint32_t h = 0; h < HEADS; h++) {
    double sq = 0.0;
    float tmp[HEAD_DIM];
    for (uint32_t d = 0; d < HEAD_DIM; d++) {
      tmp[d] = qip[h * HEAD_DIM + d] * qsp[h * HEAD_DIM + d];
      sq += (double)tmp[d] * tmp[d];
    }
    float s = fminf(QK_CLIP / (sqrtf((float)sq) + CLIP_EPS), 1.0f);
    for (uint32_t d = 0; d < HEAD_DIM; d++) {
      float ref = bf_round(bf_round(tmp[d] * s) * tau_hi);
      float got = bf16_to_f32(qhmp[h * Q_PAD * HEAD_DIM + d]);
      hi_err = fmaxf(hi_err, fabsf(got - ref));
    }
  }
  check_err("global log-scaling tau at pos 16384", hi_err, TOL_F32);

  gpu_free(&q_in);
  gpu_free(&k_in);
  gpu_free(&v_in);
  gpu_free(&r_in);
  gpu_free(&q_sc);
  gpu_free(&r_sc);
  gpu_free(&rel_proj_t);
  gpu_free(&q_hm);
  gpu_free(&k_cache);
  gpu_free(&v_cache);
  gpu_free(&r_out);
  gpu_free(&sink);
  gpu_free(&gate);
  gpu_free(&part);
  gpu_free(&out_dec);
  gpu_free(&out_pref);
  gpu_free(&dummy_tgt);
  gpu_free(&sw_k);
  gpu_free(&sw_v);
}

// Tests ink2_qkvr_prep_fp8, ink2_attend_part_fp8_rel + ink2_attend_combine,
// ink2_fp8_dequant_kv + ink2_attend_prefill_rel (sliding wrap with NaN
// sentinels), and multi-slab ink2_attend_prefill_slab_rel, and reports kernel
// timing vs BF16.
static void test_attention_fp8(Gpu *gpu, MemorySlot *slot) {
  int k_prep = gpu_find_kernel(gpu, "ink2_qkvr_prep_fp8");
  int k_prep_bf = gpu_find_kernel(gpu, "ink2_qkvr_prep");
  int k_part = gpu_find_kernel(gpu, "ink2_attend_part_fp8_rel");
  int k_part_bf = gpu_find_kernel(gpu, "ink2_attend_part_rel");
  int k_comb = gpu_find_kernel(gpu, "ink2_attend_combine");
  int k_deq = gpu_find_kernel(gpu, "ink2_fp8_dequant_kv");
  int k_slab = gpu_find_kernel(gpu, "ink2_attend_prefill_slab_rel");
  int k_pref_bf = gpu_find_kernel(gpu, "ink2_attend_prefill_rel");

  uint32_t rng = 0x91827364u;
  uint32_t past = 70, qrows = 73, total = past + qrows;
  uint32_t q_stride = ((qrows + Q_PAD - 1) / Q_PAD) * Q_PAD;
  uint32_t nparts = 4;
  uint32_t slab_cap = 2048;

  Buf q_in = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf k_in = gpu_alloc(gpu, slot, (size_t)qrows * KV_DIM * sizeof(float));
  Buf v_in = gpu_alloc(gpu, slot, (size_t)qrows * KV_DIM * sizeof(float));
  Buf r_in =
      gpu_alloc(gpu, slot, (size_t)qrows * HEADS * D_REL * sizeof(float));
  Buf q_sc = gpu_alloc(gpu, slot, (size_t)Q_DIM * sizeof(float));
  Buf r_sc = gpu_alloc(gpu, slot, (size_t)HEADS * D_REL * sizeof(float));
  Buf rel_proj_t =
      gpu_alloc(gpu, slot, (size_t)REL_EXTENT * D_REL * sizeof(uint16_t));
  Buf q_hm = gpu_alloc(gpu, slot,
                       (size_t)HEADS * q_stride * HEAD_DIM * sizeof(uint16_t));
  Buf k_fp8 = gpu_alloc(gpu, slot, (size_t)total * FP8_KV_ROW_BYTES);
  Buf v_fp8 = gpu_alloc(gpu, slot, (size_t)total * FP8_KV_ROW_BYTES);
  Buf k_bf = gpu_alloc(gpu, slot, (size_t)total * KV_DIM * sizeof(uint16_t));
  Buf v_bf = gpu_alloc(gpu, slot, (size_t)total * KV_DIM * sizeof(uint16_t));
  Buf deq_k =
      gpu_alloc(gpu, slot, (size_t)slab_cap * KV_DIM * sizeof(uint16_t));
  Buf deq_v =
      gpu_alloc(gpu, slot, (size_t)slab_cap * KV_DIM * sizeof(uint16_t));
  Buf slab_ml = gpu_alloc(gpu, slot, (size_t)512 * HEADS * 2 * sizeof(float));
  Buf r_out =
      gpu_alloc(gpu, slot, (size_t)qrows * HEADS * D_REL * sizeof(float));
  Buf sink = gpu_alloc(gpu, slot, (size_t)qrows * HEADS * sizeof(float));
  Buf gate = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf part = gpu_alloc(
      gpu, slot, (size_t)qrows * HEADS * nparts * PART_FLOATS * sizeof(float));
  Buf out_dec = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf out_pref = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf out_bf = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf dummy_tgt = gpu_alloc(gpu, slot, sizeof(KvTarget));

  float *qip = (float *)q_in.ptr, *kip = (float *)k_in.ptr,
        *vip = (float *)v_in.ptr, *rip = (float *)r_in.ptr;
  float *qsp = (float *)q_sc.ptr, *rsp = (float *)r_sc.ptr,
        *skp = (float *)sink.ptr, *gtp = (float *)gate.ptr;
  uint16_t *rpp = (uint16_t *)rel_proj_t.ptr, *kbfp = (uint16_t *)k_bf.ptr,
           *vbfp = (uint16_t *)v_bf.ptr;
  uint8_t *kfp = (uint8_t *)k_fp8.ptr, *vfp = (uint8_t *)v_fp8.ptr;

  for (uint32_t i = 0; i < qrows * Q_DIM; i++) qip[i] = rng_f32(&rng) * 4.0f;
  for (uint32_t i = 0; i < qrows * KV_DIM; i++) {
    kip[i] = rng_f32(&rng) * 4.0f;
    vip[i] = rng_f32(&rng) * 2.0f;
  }
  // Force row 0 head 0 of K and V to exact zeros to verify zero-amax handling.
  for (uint32_t d = 0; d < HEAD_DIM; d++) {
    kip[d] = 0.0f;
    vip[d] = 0.0f;
  }
  for (uint32_t i = 0; i < qrows * HEADS * D_REL; i++)
    rip[i] = rng_f32(&rng) * 3.0f;
  for (uint32_t i = 0; i < Q_DIM; i++) qsp[i] = 0.5f + rng_f32(&rng) * 0.5f;
  for (uint32_t i = 0; i < HEADS * D_REL; i++)
    rsp[i] = 0.5f + rng_f32(&rng) * 0.5f;
  for (uint32_t k = 0; k < D_REL; k++)
    for (uint32_t d = 0; d < REL_EXTENT; d++)
      rpp[d * D_REL + k] = f32_to_bf16(rng_f32(&rng) * 0.2f);
  for (uint32_t j = 0; j < past; j++) {
    for (uint32_t kh = 0; kh < KV_HEADS; kh++) {
      float khv[HEAD_DIM], vhv[HEAD_DIM];
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        khv[d] = rng_f32(&rng) * 1.2f;
        vhv[d] = rng_f32(&rng) * 1.2f;
        kbfp[(size_t)j * KV_DIM + kh * HEAD_DIM + d] = f32_to_bf16(khv[d]);
        vbfp[(size_t)j * KV_DIM + kh * HEAD_DIM + d] = f32_to_bf16(vhv[d]);
      }
      fp8_kv_pack_head(kfp, j, kh, khv);
      fp8_kv_pack_head(vfp, j, kh, vhv);
    }
  }
  for (uint32_t i = 0; i < qrows * HEADS; i++) skp[i] = rng_f32(&rng) * 2.0f;
  for (uint32_t i = 0; i < qrows * Q_DIM; i++) gtp[i] = rng_f32(&rng) * 2.0f;
  memset(q_hm.ptr, 0, q_hm.size);

  QkvrParam qp = {.rows = qrows,
                  .q_stride = q_stride,
                  .pos0 = past,
                  .ring_rows = 0,
                  .is_global = 1,
                  .batched = 0};
  AttendDecodeParam adp = {.rows = qrows,
                           .q_stride = q_stride,
                           .pos0 = past,
                           .ring_rows = 0,
                           .window = 0,
                           .nparts = nparts,
                           .part_stride = nparts,
                           .batched = 0};
  AttendPrefillParam app = {.rows = qrows,
                            .q_stride = q_stride,
                            .pos0 = past,
                            .ring_rows = 0,
                            .window = 0};

  // Exercise 3-slab global attention (64 + 72 + 7 = 143): Q-tile 0 ends at
  // pos 133, so slab 2 (k_start=136, is_last=1) exercises the skip+finalize
  // path for Q-tile 0 while extending Q-tile 1.
  uint32_t slabs[3][2] = {{0, 64}, {64, 72}, {136, total - 136}};
  uint32_t qt_grid = ((qrows + PREFILL_Q_GROUP - 1) / PREFILL_Q_GROUP) * HEADS;

  GpuCommandBuffer cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep_bf,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, k_bf, v_bf, r_out,
                 dummy_tgt},
         11, &qp, sizeof qp, QKVR_HEADS, qrows, 1, QKVR_THREADS, 1, 1);
  run_op(&cmd, k_pref_bf,
         (Buf[]){q_hm, k_bf, v_bf, r_out, rel_proj_t, sink, gate, out_bf}, 8,
         &app, sizeof app, qt_grid, 1, 1, PREFILL_THREADS, 1, 1);
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, k_fp8, v_fp8, r_out,
                 dummy_tgt},
         11, &qp, sizeof qp, QKVR_HEADS, qrows, 1, QKVR_THREADS, 1, 1);
  run_op(&cmd, k_part,
         (Buf[]){q_hm, k_fp8, v_fp8, r_out, rel_proj_t, dummy_tgt, part}, 7,
         &adp, sizeof adp, KV_HEADS, nparts, qrows, DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_dec}, 4, &adp, sizeof adp,
         HEADS, qrows, 1, COMBINE_THREADS, 1, 1);
  for (int si = 0; si < 3; si++) {
    Fp8DequantParam dp = {slabs[si][0], slabs[si][1], 0u, 0u, 0u};
    AttendSlabParam sp = {qrows,
                          q_stride,
                          past,
                          slabs[si][0],
                          slabs[si][1],
                          si == 0 ? 1u : 0u,
                          si == 2 ? 1u : 0u};
    run_op(&cmd, k_deq, (Buf[]){k_fp8, v_fp8, deq_k, deq_v}, 4, &dp, sizeof dp,
           slabs[si][1], 1, 1, ROW_THREADS, 1, 1);
    run_op(&cmd, k_slab,
           (Buf[]){q_hm, deq_k, deq_v, r_out, rel_proj_t, sink, gate, out_pref,
                   slab_ml},
           9, &sp, sizeof sp, qt_grid, 1, 1, PREFILL_THREADS, 1, 1);
  }
  gpu_commit(&cmd);
  gpu_sync(gpu);

  // Verify no FP8 NaN codes (0x7F/0xFF), zero head encodes cleanly, and
  // dequantized values match CPU K clip / V RMSNorm within FP8 step bounds.
  int no_nan = 1, zero_head_ok = 1;
  float kv_rel_err = 0.0f;
  for (uint32_t r = 0; r < qrows; r++) {
    uint32_t sl = past + r;
    const uint8_t *kr = kfp + (size_t)sl * FP8_KV_ROW_BYTES;
    const uint8_t *vr = vfp + (size_t)sl * FP8_KV_ROW_BYTES;
    for (uint32_t i = 0; i < KV_DIM; i++)
      if ((kr[i] & 0x7Fu) == 0x7Fu || (vr[i] & 0x7Fu) == 0x7Fu) no_nan = 0;
    for (uint32_t kh = 0; kh < KV_HEADS; kh++) {
      double ksq = 0.0, vsq = 0.0;
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        float kv = kip[r * KV_DIM + kh * HEAD_DIM + d];
        float vv = vip[r * KV_DIM + kh * HEAD_DIM + d];
        ksq += (double)kv * kv;
        vsq += (double)vv * vv;
      }
      float ks = fminf(QK_CLIP / (sqrtf((float)ksq) + CLIP_EPS), 1.0f);
      float vinv = 1.0f / sqrtf((float)(vsq / HEAD_DIM) + RMS_EPS);
      float kamax = 0.0f, vamax = 0.0f;
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        kamax = fmaxf(kamax, fabsf(kip[r * KV_DIM + kh * HEAD_DIM + d] * ks));
        vamax = fmaxf(vamax, fabsf(vip[r * KV_DIM + kh * HEAD_DIM + d] * vinv));
      }
      if (r == 0 && kh == 0) {
        uint16_t ks16, vs16;
        memcpy(&ks16, kr + FP8_KV_SCALES_OFF, sizeof ks16);
        memcpy(&vs16, vr + FP8_KV_SCALES_OFF, sizeof vs16);
        if (ks16 != 0 || vs16 != 0) zero_head_ok = 0;
        for (uint32_t d = 0; d < HEAD_DIM; d++)
          if (kr[d] != 0 || vr[d] != 0) zero_head_ok = 0;
        continue;
      }
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        float rk = kip[r * KV_DIM + kh * HEAD_DIM + d] * ks;
        float rv = vip[r * KV_DIM + kh * HEAD_DIM + d] * vinv;
        float gk = fp8_kv_get(kfp, sl, kh, d);
        float gv = fp8_kv_get(vfp, sl, kh, d);
        kv_rel_err = fmaxf(kv_rel_err, fabsf(gk - rk) / fmaxf(kamax, 1e-6f));
        kv_rel_err = fmaxf(kv_rel_err, fabsf(gv - rv) / fmaxf(vamax, 1e-6f));
      }
    }
  }
  check(no_nan, "ink2_qkvr_prep_fp8 never emits FP8 NaN codes");
  check(zero_head_ok, "ink2_qkvr_prep_fp8 encodes all-zero head to 0");
  check_err("ink2_qkvr_prep_fp8 relative quantization error", kv_rel_err,
            0.07f);

  float scale = 1.0f / sqrtf((float)HEAD_DIM);
  float dec_err = 0.0f, pref_err = 0.0f, vs_bf_err = 0.0f;
  const uint16_t *qhmp = (const uint16_t *)q_hm.ptr;
  const float *rop = (const float *)r_out.ptr,
              *odp = (const float *)out_dec.ptr,
              *opp = (const float *)out_pref.ptr,
              *obp = (const float *)out_bf.ptr;
  for (uint32_t r = 0; r < qrows; r++) {
    uint32_t qpos = past + r;
    for (uint32_t h = 0; h < HEADS; h++) {
      uint32_t kvh = h / GQA;
      float sc[160], mx = skp[r * HEADS + h];
      for (uint32_t j = 0; j <= qpos; j++) {
        double dotv = 0.0;
        for (uint32_t d = 0; d < HEAD_DIM; d++) {
          float qv = bf16_to_f32(qhmp[(h * q_stride + r) * HEAD_DIM + d]);
          dotv += (double)qv * fp8_kv_get(kfp, j, kvh, d);
        }
        float val = (float)dotv * scale;
        uint32_t dist = qpos - j;
        if (dist < REL_EXTENT) {
          float rb = 0.0f;
          for (uint32_t k = 0; k < D_REL; k++)
            rb += rop[(r * HEADS + h) * D_REL + k] *
                  bf16_to_f32(rpp[dist * D_REL + k]);
          val += rb;
        }
        sc[j] = val;
        mx = fmaxf(mx, val);
      }
      float denom = expf(skp[r * HEADS + h] - mx);
      for (uint32_t j = 0; j <= qpos; j++) {
        sc[j] = expf(sc[j] - mx);
        denom += sc[j];
      }
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        float acc = 0.0f;
        for (uint32_t j = 0; j <= qpos; j++)
          acc += sc[j] * fp8_kv_get(vfp, j, kvh, d);
        float v = bf_round(acc / denom);
        float ref = bf_round(v * cpu_sigm(gtp[r * Q_DIM + h * HEAD_DIM + d]));
        uint32_t idx = r * Q_DIM + h * HEAD_DIM + d;
        dec_err = fmaxf(dec_err, fabsf(odp[idx] - ref));
        pref_err = fmaxf(pref_err, fabsf(opp[idx] - ref));
        vs_bf_err = fmaxf(vs_bf_err, fabsf(opp[idx] - obp[idx]));
      }
    }
  }
  check_err("ink2_attend_part_fp8_rel global", dec_err, TOL_ATTN);
  check_err("ink2_attend_prefill_slab_rel global (3 slabs)", pref_err,
            TOL_ATTN);
  check_err("FP8 vs BF16 global attention", vs_bf_err, TOL_FP8_VS_BF16);

  // Sliding window with ring wrap-around and NaN sentinels in unused slots.
  uint32_t ring_rows = WINDOW + 96, sw_pos0 = 1130, sw_rows = 73;
  uint32_t sw_qstride = ((sw_rows + Q_PAD - 1) / Q_PAD) * Q_PAD;
  Buf sw_k = gpu_alloc(gpu, slot, (size_t)ring_rows * FP8_KV_ROW_BYTES);
  Buf sw_v = gpu_alloc(gpu, slot, (size_t)ring_rows * FP8_KV_ROW_BYTES);
  uint8_t *swkp = (uint8_t *)sw_k.ptr, *swvp = (uint8_t *)sw_v.ptr;
  for (uint32_t sl = 0; sl < ring_rows; sl++) {
    for (uint32_t kh = 0; kh < KV_HEADS; kh++) {
      float khv[HEAD_DIM], vhv[HEAD_DIM];
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        khv[d] = rng_f32(&rng) * 0.8f;
        vhv[d] = rng_f32(&rng) * 0.8f;
      }
      fp8_kv_pack_head(swkp, sl, kh, khv);
      fp8_kv_pack_head(swvp, sl, kh, vhv);
    }
  }
  uint32_t unused_lo = (sw_pos0 + sw_rows) % ring_rows;
  uint32_t unused_hi = (sw_pos0 + 1 - WINDOW) % ring_rows;
  for (uint32_t sl = unused_lo; sl < unused_hi; sl++) {
    uint8_t *kr = swkp + (size_t)sl * FP8_KV_ROW_BYTES;
    uint8_t *vr = swvp + (size_t)sl * FP8_KV_ROW_BYTES;
    memset(kr, 0x7F, KV_DIM);
    memset(vr, 0x7F, KV_DIM);
    for (uint32_t kh = 0; kh < KV_HEADS; kh++) {
      uint16_t hnan = 0x7E00u;
      memcpy(kr + FP8_KV_SCALES_OFF + (size_t)kh * 2, &hnan, sizeof hnan);
      memcpy(vr + FP8_KV_SCALES_OFF + (size_t)kh * 2, &hnan, sizeof hnan);
    }
  }
  QkvrParam sw_qp = {.rows = sw_rows,
                     .q_stride = sw_qstride,
                     .pos0 = sw_pos0,
                     .ring_rows = ring_rows,
                     .is_global = 0,
                     .batched = 0};
  AttendDecodeParam sw_adp = {.rows = sw_rows,
                              .q_stride = sw_qstride,
                              .pos0 = sw_pos0,
                              .ring_rows = ring_rows,
                              .window = WINDOW,
                              .nparts = nparts,
                              .part_stride = nparts,
                              .batched = 0};
  AttendPrefillParam sw_app = {.rows = sw_rows,
                               .q_stride = sw_qstride,
                               .pos0 = sw_pos0,
                               .ring_rows = ring_rows,
                               .window = WINDOW};

  Fp8DequantParam sw_dp = {0u, ring_rows, 0u, 0u, 0u};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, sw_k, sw_v, r_out,
                 dummy_tgt},
         11, &sw_qp, sizeof sw_qp, QKVR_HEADS, sw_rows, 1, QKVR_THREADS, 1, 1);
  run_op(&cmd, k_part,
         (Buf[]){q_hm, sw_k, sw_v, r_out, rel_proj_t, dummy_tgt, part}, 7,
         &sw_adp, sizeof sw_adp, KV_HEADS, nparts, sw_rows, DECODE_THREADS, 1,
         1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_dec}, 4, &sw_adp,
         sizeof sw_adp, HEADS, sw_rows, 1, COMBINE_THREADS, 1, 1);
  run_op(&cmd, k_deq, (Buf[]){sw_k, sw_v, deq_k, deq_v}, 4, &sw_dp,
         sizeof sw_dp, ring_rows, 1, 1, ROW_THREADS, 1, 1);
  run_op(&cmd, k_pref_bf,
         (Buf[]){q_hm, deq_k, deq_v, r_out, rel_proj_t, sink, gate, out_pref},
         8, &sw_app, sizeof sw_app,
         ((sw_rows + PREFILL_Q_GROUP - 1) / PREFILL_Q_GROUP) * HEADS, 1, 1,
         PREFILL_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float sw_diff = 0.0f;
  int sw_finite = 1;
  for (uint32_t i = 0; i < sw_rows * Q_DIM; i++) {
    if (!isfinite(odp[i]) || !isfinite(opp[i])) sw_finite = 0;
    sw_diff = fmaxf(sw_diff, fabsf(odp[i] - opp[i]));
  }
  check(sw_finite, "sliding FP8 decode and prefill outputs are finite");
  check_err("sliding FP8 decode vs prefill (ring wrap)", sw_diff, TOL_ATTN);

  // Batched multi-state FP8 prep + decode across 2 resident states.
  gpu_set_resident(&k_fp8, 1);
  gpu_set_resident(&v_fp8, 1);
  gpu_set_resident(&sw_k, 1);
  gpu_set_resident(&sw_v, 1);
  gpu_commit_residency(gpu);

  Buf btgt = gpu_alloc(gpu, slot, 2 * sizeof(KvTarget));
  KvTarget *bt = (KvTarget *)btgt.ptr;
  bt[0] = (KvTarget){.k = k_fp8.address + k_fp8.off,
                     .v = v_fp8.address + v_fp8.off,
                     .pos = past + 2,
                     .ring_rows = 0};
  bt[1] = (KvTarget){.k = sw_k.address + sw_k.off,
                     .v = sw_v.address + sw_v.off,
                     .pos = sw_pos0 + 5,
                     .ring_rows = ring_rows};
  QkvrParam bqp = {.rows = 2,
                   .q_stride = Q_PAD,
                   .pos0 = 0,
                   .ring_rows = 0,
                   .is_global = 0,
                   .batched = 1};
  AttendDecodeParam badp = {.rows = 2,
                            .q_stride = Q_PAD,
                            .pos0 = 0,
                            .ring_rows = 0,
                            .window = WINDOW,
                            .nparts = nparts,
                            .part_stride = nparts,
                            .batched = 1};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, k_fp8, v_fp8, r_out,
                 btgt},
         11, &bqp, sizeof bqp, QKVR_HEADS, 2, 1, QKVR_THREADS, 1, 1);
  run_op(&cmd, k_part,
         (Buf[]){q_hm, k_fp8, v_fp8, r_out, rel_proj_t, btgt, part}, 7, &badp,
         sizeof badp, KV_HEADS, nparts, 2, DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_dec}, 4, &badp,
         sizeof badp, HEADS, 2, 1, COMBINE_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float bat_err = 0.0f;
  for (uint32_t br = 0; br < 2; br++) {
    uint32_t bpos = bt[br].pos, bring = bt[br].ring_rows;
    const uint8_t *bk = br == 0 ? kfp : swkp;
    const uint8_t *bv = br == 0 ? vfp : swvp;
    uint32_t klo = bpos + 1 > WINDOW ? bpos + 1 - WINDOW : 0;
    for (uint32_t h = 0; h < HEADS; h++) {
      uint32_t kvh = h / GQA;
      float sc[WINDOW], mx = skp[br * HEADS + h];
      for (uint32_t j = klo; j <= bpos; j++) {
        uint32_t sl = bring ? (j % bring) : j;
        double dotv = 0.0;
        for (uint32_t d = 0; d < HEAD_DIM; d++)
          dotv += (double)bf16_to_f32(qhmp[(h * Q_PAD + br) * HEAD_DIM + d]) *
                  fp8_kv_get(bk, sl, kvh, d);
        float val = (float)dotv * scale;
        uint32_t dist = bpos - j;
        if (dist < REL_EXTENT) {
          for (uint32_t k = 0; k < D_REL; k++)
            val += rop[(br * HEADS + h) * D_REL + k] *
                   bf16_to_f32(rpp[dist * D_REL + k]);
        }
        sc[j - klo] = val;
        mx = fmaxf(mx, val);
      }
      float den = expf(skp[br * HEADS + h] - mx);
      for (uint32_t j = 0; j <= bpos - klo; j++) {
        sc[j] = expf(sc[j] - mx);
        den += sc[j];
      }
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        float acc = 0.0f;
        for (uint32_t j = klo; j <= bpos; j++) {
          uint32_t sl = bring ? (j % bring) : j;
          acc += sc[j - klo] * fp8_kv_get(bv, sl, kvh, d);
        }
        float ref = bf_round(bf_round(acc / den) *
                             cpu_sigm(gtp[br * Q_DIM + h * HEAD_DIM + d]));
        bat_err =
            fmaxf(bat_err, fabsf(odp[br * Q_DIM + h * HEAD_DIM + d] - ref));
      }
    }
  }
  check_err("batched FP8 prep + attend_part_fp8_rel", bat_err, TOL_ATTN);

  // Isolated kernel timing: BF16 vs FP8 prefill (512 @4096 global) and decode
  // (1 @8192 global).
  uint32_t b_rows = 512, b_pos0 = 4096, b_kv = 8192 + 1, b_parts = 16;
  Buf bq = gpu_alloc(gpu, slot,
                     (size_t)HEADS * b_rows * HEAD_DIM * sizeof(uint16_t));
  Buf bkb = gpu_alloc(gpu, slot, (size_t)b_kv * KV_DIM * sizeof(uint16_t));
  Buf bvb = gpu_alloc(gpu, slot, (size_t)b_kv * KV_DIM * sizeof(uint16_t));
  Buf bkf = gpu_alloc(gpu, slot, (size_t)b_kv * FP8_KV_ROW_BYTES);
  Buf bvf = gpu_alloc(gpu, slot, (size_t)b_kv * FP8_KV_ROW_BYTES);
  Buf brout =
      gpu_alloc(gpu, slot, (size_t)b_rows * HEADS * D_REL * sizeof(float));
  Buf bsink = gpu_alloc(gpu, slot, (size_t)b_rows * HEADS * sizeof(float));
  Buf bgate = gpu_alloc(gpu, slot, (size_t)b_rows * Q_DIM * sizeof(float));
  Buf bout = gpu_alloc(gpu, slot, (size_t)b_rows * Q_DIM * sizeof(float));
  Buf bpart = gpu_alloc(gpu, slot,
                        (size_t)HEADS * b_parts * PART_FLOATS * sizeof(float));
  memset(bq.ptr, 0, bq.size);
  memset(bkb.ptr, 0, bkb.size);
  memset(bvb.ptr, 0, bvb.size);
  memset(bkf.ptr, 0, bkf.size);
  memset(bvf.ptr, 0, bvf.size);
  memset(brout.ptr, 0, brout.size);
  memset(bsink.ptr, 0, bsink.size);
  memset(bgate.ptr, 0, bgate.size);

  AttendPrefillParam bp = {.rows = b_rows,
                           .q_stride = b_rows,
                           .pos0 = b_pos0,
                           .ring_rows = 0,
                           .window = 0};
  AttendPrefillParam bsw = {.rows = b_rows,
                            .q_stride = b_rows,
                            .pos0 = 2048,
                            .ring_rows = 1040,
                            .window = WINDOW};
  AttendDecodeParam bd = {.rows = 1,
                          .q_stride = b_rows,
                          .pos0 = 8192,
                          .ring_rows = 0,
                          .window = 0,
                          .nparts = b_parts,
                          .part_stride = b_parts,
                          .batched = 0};
  uint32_t b_tg = (b_rows / PREFILL_Q_GROUP) * HEADS;
  double t_pref_bf = 0.0, t_pref_fp8 = 0.0, t_sw_bf = 0.0, t_sw_fp8 = 0.0,
         t_dec_bf = 0.0, t_dec_fp8 = 0.0;
  for (int it = 0; it < 13; it++) {
    double t0 = now();
    cmd = gpu_begin(gpu);
    run_op(&cmd, k_pref_bf,
           (Buf[]){bq, bkb, bvb, brout, rel_proj_t, bsink, bgate, bout}, 8, &bp,
           sizeof bp, b_tg, 1, 1, PREFILL_THREADS, 1, 1);
    gpu_commit(&cmd);
    gpu_sync(gpu);
    if (it >= 3) t_pref_bf += now() - t0;

    t0 = now();
    cmd = gpu_begin(gpu);
    uint32_t g_total = b_pos0 + b_rows;
    for (uint32_t ks = 0; ks < g_total; ks += slab_cap) {
      uint32_t kc = g_total - ks;
      if (kc > slab_cap) kc = slab_cap;
      Fp8DequantParam dp = {ks, kc, 0u, 0u, 0u};
      AttendSlabParam sp = {b_rows,
                            b_rows,
                            b_pos0,
                            ks,
                            kc,
                            ks == 0u ? 1u : 0u,
                            ks + kc == g_total ? 1u : 0u};
      run_op(&cmd, k_deq, (Buf[]){bkf, bvf, deq_k, deq_v}, 4, &dp, sizeof dp,
             kc, 1, 1, ROW_THREADS, 1, 1);
      run_op(&cmd, k_slab,
             (Buf[]){bq, deq_k, deq_v, brout, rel_proj_t, bsink, bgate, bout,
                     slab_ml},
             9, &sp, sizeof sp, b_tg, 1, 1, PREFILL_THREADS, 1, 1);
    }
    gpu_commit(&cmd);
    gpu_sync(gpu);
    if (it >= 3) t_pref_fp8 += now() - t0;

    t0 = now();
    cmd = gpu_begin(gpu);
    run_op(&cmd, k_pref_bf,
           (Buf[]){bq, bkb, bvb, brout, rel_proj_t, bsink, bgate, bout}, 8,
           &bsw, sizeof bsw, b_tg, 1, 1, PREFILL_THREADS, 1, 1);
    gpu_commit(&cmd);
    gpu_sync(gpu);
    if (it >= 3) t_sw_bf += now() - t0;

    t0 = now();
    cmd = gpu_begin(gpu);
    Fp8DequantParam bsw_dp = {0u, 1040u, 0u, 0u, 0u};
    run_op(&cmd, k_deq, (Buf[]){bkf, bvf, deq_k, deq_v}, 4, &bsw_dp,
           sizeof bsw_dp, 1040u, 1, 1, ROW_THREADS, 1, 1);
    run_op(&cmd, k_pref_bf,
           (Buf[]){bq, deq_k, deq_v, brout, rel_proj_t, bsink, bgate, bout}, 8,
           &bsw, sizeof bsw, b_tg, 1, 1, PREFILL_THREADS, 1, 1);
    gpu_commit(&cmd);
    gpu_sync(gpu);
    if (it >= 3) t_sw_fp8 += now() - t0;

    t0 = now();
    cmd = gpu_begin(gpu);
    run_op(&cmd, k_part_bf,
           (Buf[]){bq, bkb, bvb, brout, rel_proj_t, dummy_tgt, bpart}, 7, &bd,
           sizeof bd, KV_HEADS, b_parts, 1, DECODE_THREADS, 1, 1);
    gpu_commit(&cmd);
    gpu_sync(gpu);
    if (it >= 3) t_dec_bf += now() - t0;

    t0 = now();
    cmd = gpu_begin(gpu);
    run_op(&cmd, k_part,
           (Buf[]){bq, bkf, bvf, brout, rel_proj_t, dummy_tgt, bpart}, 7, &bd,
           sizeof bd, KV_HEADS, b_parts, 1, DECODE_THREADS, 1, 1);
    gpu_commit(&cmd);
    gpu_sync(gpu);
    if (it >= 3) t_dec_fp8 += now() - t0;
  }
  printf("timing (10-run mean): global 512@4096 BF16 %.3f ms vs FP8 %.3f ms; "
         "slide 512@2048 BF16 %.3f ms vs FP8 %.3f ms; "
         "decode 1@8192 BF16 %.3f ms vs FP8 %.3f ms\n",
         100.0 * t_pref_bf, 100.0 * t_pref_fp8, 100.0 * t_sw_bf,
         100.0 * t_sw_fp8, 100.0 * t_dec_bf, 100.0 * t_dec_fp8);

  gpu_free(&q_in);
  gpu_free(&k_in);
  gpu_free(&v_in);
  gpu_free(&r_in);
  gpu_free(&q_sc);
  gpu_free(&r_sc);
  gpu_free(&rel_proj_t);
  gpu_free(&q_hm);
  gpu_free(&k_fp8);
  gpu_free(&v_fp8);
  gpu_free(&k_bf);
  gpu_free(&v_bf);
  gpu_free(&deq_k);
  gpu_free(&deq_v);
  gpu_free(&slab_ml);
  gpu_free(&r_out);
  gpu_free(&sink);
  gpu_free(&gate);
  gpu_free(&part);
  gpu_free(&out_dec);
  gpu_free(&out_pref);
  gpu_free(&out_bf);
  gpu_free(&dummy_tgt);
  gpu_free(&sw_k);
  gpu_free(&sw_v);
  gpu_free(&btgt);
  gpu_free(&bq);
  gpu_free(&bkb);
  gpu_free(&bvb);
  gpu_free(&bkf);
  gpu_free(&bvf);
  gpu_free(&brout);
  gpu_free(&bsink);
  gpu_free(&bgate);
  gpu_free(&bout);
  gpu_free(&bpart);
}

// Tests ink2_route_topk, NVFP4 MoE (mv and mm paths), MXFP8 MoE (mv and mm
// paths), and ink2_moe_combine.
static void test_router_and_moe(Gpu *gpu, MemorySlot *slot) {
  int k_route = gpu_find_kernel(gpu, "ink2_route_topk");
  int k_gather = gpu_find_kernel(gpu, "ink2_moe_gather_bf16");
  int k_nv_up_mv = gpu_find_kernel(gpu, "ink2_moe_nvfp4_up_mv");
  int k_nv_dn_mv = gpu_find_kernel(gpu, "ink2_moe_nvfp4_down_mv");
  int k_nv_up_mm = gpu_find_kernel(gpu, "ink2_moe_nvfp4_up_mm");
  int k_nv_dn_mm = gpu_find_kernel(gpu, "ink2_moe_nvfp4_down_mm");
  int k_mx_up_mv = gpu_find_kernel(gpu, "ink2_moe_mxfp8_up_mv");
  int k_mx_dn_mv = gpu_find_kernel(gpu, "ink2_moe_mxfp8_down_mv");
  int k_mx_up_mm = gpu_find_kernel(gpu, "ink2_moe_mxfp8_up_mm");
  int k_mx_dn_mm = gpu_find_kernel(gpu, "ink2_moe_mxfp8_down_mm");
  int k_comb = gpu_find_kernel(gpu, "ink2_moe_combine");

  uint32_t rng = 0xdeadbeefu;
  uint32_t rrows = 4;
  Buf rlog = gpu_alloc(gpu, slot, (size_t)rrows * EXPERTS * sizeof(float));
  Buf rbias = gpu_alloc(gpu, slot, (size_t)EXPERTS * sizeof(float));
  Buf rids = gpu_alloc(gpu, slot, (size_t)rrows * TOPK * sizeof(uint32_t));
  Buf rw = gpu_alloc(gpu, slot, (size_t)rrows * TOPK * sizeof(float));

  float *rlp = (float *)rlog.ptr, *rbp = (float *)rbias.ptr;
  for (uint32_t i = 0; i < rrows * EXPERTS; i++) rlp[i] = rng_f32(&rng) * 3.0f;
  for (uint32_t i = 0; i < EXPERTS; i++) rbp[i] = rng_f32(&rng) * 0.5f;
  // Force an exact tie on row 0 between experts 12 and 77.
  rlp[12] = 5.0f;
  rlp[77] = 5.0f;
  rbp[12] = 0.25f;
  rbp[77] = 0.25f;

  RouteParam rp = {
      .rows = rrows, .experts = EXPERTS, .topk = TOPK, .scale = ROUTE_SCALE};
  GpuCommandBuffer cmd = gpu_begin(gpu);
  run_op(&cmd, k_route, (Buf[]){rlog, rbias, rids, rw}, 4, &rp, sizeof rp,
         rrows, 1, 1, ROUTE_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  const uint32_t *idp = (const uint32_t *)rids.ptr;
  const float *rwp = (const float *)rw.ptr;
  int ids_ok = 1;
  float rw_err = 0.0f;
  for (uint32_t r = 0; r < rrows; r++) {
    uint32_t ref_id[TOPK];
    float sc[EXPERTS], key[EXPERTS];
    for (uint32_t e = 0; e < EXPERTS; e++) {
      sc[e] = cpu_sigm(rlp[r * EXPERTS + e]);
      key[e] = sc[e] + rbp[e];
    }
    int used[EXPERTS] = {0};
    float sum = 0.0f;
    for (uint32_t k = 0; k < TOPK; k++) {
      uint32_t best = 0;
      float best_k = -INFINITY;
      for (uint32_t e = 0; e < EXPERTS; e++) {
        if (!used[e] && key[e] > best_k) best_k = key[e], best = e;
      }
      used[best] = 1;
      ref_id[k] = best;
      sum += sc[best];
    }
    for (uint32_t k = 0; k < TOPK; k++) {
      if (idp[r * TOPK + k] != ref_id[k]) ids_ok = 0;
      float ref_w = sc[ref_id[k]] * ROUTE_SCALE / (sum + ROUTE_EPS);
      rw_err = fmaxf(rw_err, fabsf(rwp[r * TOPK + k] - ref_w));
    }
  }
  check(ids_ok, "ink2_route_topk expert ids and tie break");
  check_err("ink2_route_topk weights", rw_err, TOL_F32);

  // Test NVFP4 and MXFP8 experts on 2 experts with small tile (3 pairs -> _mv)
  // and large tile (11 pairs -> _mm) in the SAME batch (14 tokens).
  uint32_t dim = 128, inter = 64, n13 = 2 * inter, nexp = 2;
  uint32_t tokens = 14, topk_small = 1, npairs = tokens;
  Buf x = gpu_alloc(gpu, slot, (size_t)tokens * dim * sizeof(float));
  Buf x_bf =
      gpu_alloc(gpu, slot, (size_t)(npairs + MM_TILE) * dim * sizeof(uint16_t));
  Buf ptok = gpu_alloc(gpu, slot, (size_t)npairs * sizeof(int));
  Buf pw = gpu_alloc(gpu, slot, (size_t)npairs * sizeof(float));
  Buf tp = gpu_alloc(gpu, slot, (size_t)tokens * sizeof(int));
  Buf tiles = gpu_alloc(gpu, slot, 2 * sizeof(MoeTile));
  Buf h_bf = gpu_alloc(gpu, slot,
                       (size_t)(npairs + MM_TILE) * inter * sizeof(uint16_t));
  Buf y_pair = gpu_alloc(gpu, slot, (size_t)npairs * dim * sizeof(float));
  Buf y_out = gpu_alloc(gpu, slot, (size_t)tokens * dim * sizeof(float));

  float *xp = (float *)x.ptr, *pwp = (float *)pw.ptr;
  int *ptp = (int *)ptok.ptr, *tpp = (int *)tp.ptr;
  for (uint32_t i = 0; i < tokens * dim; i++)
    xp[i] = bf_round(rng_f32(&rng) * 0.5f);
  for (uint32_t i = 0; i < npairs; i++) {
    ptp[i] = (int)i;
    tpp[i] = (int)i;
    pwp[i] = 0.5f + rng_f32(&rng) * 0.3f;
  }
  MoeTile *tlp = (MoeTile *)tiles.ptr;
  tlp[0] = (MoeTile){.expert = 0, .start = 0, .count = 3, .pad = 0};
  tlp[1] = (MoeTile){.expert = 1, .start = 3, .count = 11, .pad = 0};
  memset(x_bf.ptr, 0, x_bf.size);
  memset(h_bf.ptr, 0, h_bf.size);

  Buf nv_w13 = gpu_alloc(gpu, slot, (size_t)nexp * n13 * (dim / 2));
  Buf nv_s13 = gpu_alloc(gpu, slot, (size_t)nexp * n13 * (dim / NVFP4_BLOCK));
  Buf nv_f13 = gpu_alloc(gpu, slot, (size_t)nexp * sizeof(float));
  Buf nv_w2 = gpu_alloc(gpu, slot, (size_t)nexp * dim * (inter / 2));
  Buf nv_s2 = gpu_alloc(gpu, slot, (size_t)nexp * dim * (inter / NVFP4_BLOCK));
  Buf nv_f2 = gpu_alloc(gpu, slot, (size_t)nexp * sizeof(float));
  Buf nv_refs = gpu_alloc(gpu, slot, (size_t)nexp * sizeof(ExpertRef));

  uint8_t *nw13 = nv_w13.ptr, *ns13 = nv_s13.ptr, *nw2 = nv_w2.ptr,
          *ns2 = nv_s2.ptr;
  float *nf13 = (float *)nv_f13.ptr, *nf2 = (float *)nv_f2.ptr;
  for (size_t i = 0; i < nv_w13.size; i++) nw13[i] = (uint8_t)rng_next(&rng);
  for (size_t i = 0; i < nv_s13.size; i++)
    ns13[i] = (uint8_t)(0x28u + (rng_next(&rng) % 0x18u));
  for (size_t i = 0; i < nv_w2.size; i++) nw2[i] = (uint8_t)rng_next(&rng);
  for (size_t i = 0; i < nv_s2.size; i++)
    ns2[i] = (uint8_t)(0x28u + (rng_next(&rng) % 0x18u));
  nf13[0] = 0.13f;
  nf13[1] = 0.17f;
  nf2[0] = 0.11f;
  nf2[1] = 0.19f;
  ExpertRef *nref = (ExpertRef *)nv_refs.ptr;
  for (uint32_t e = 0; e < nexp; e++) {
    nref[e] = (ExpertRef){
        .w13 = nv_w13.address + nv_w13.off + (uint64_t)e * n13 * (dim / 2),
        .s13 = nv_s13.address + nv_s13.off +
               (uint64_t)e * n13 * (dim / NVFP4_BLOCK),
        .w2 = nv_w2.address + nv_w2.off + (uint64_t)e * dim * (inter / 2),
        .s2 = nv_s2.address + nv_s2.off +
              (uint64_t)e * dim * (inter / NVFP4_BLOCK)};
  }

  uint32_t dim4 = dim / VEC4_WIDTH;
  MoeParam mp13 = {.n = n13,
                   .k = dim,
                   .npairs = npairs,
                   .ntiles = 2,
                   .gate_cap = GATE_CAP,
                   .up_cap = UP_CAP};
  MoeParam mp2 = {.n = dim,
                  .k = inter,
                  .npairs = npairs,
                  .ntiles = 2,
                  .gate_cap = GATE_CAP,
                  .up_cap = UP_CAP};
  MoeCombineParam mcp = {.rows = tokens, .dim = dim, .topk = topk_small};

  cmd = gpu_begin(gpu);
  gpu_declare_read(&cmd, &nv_w13);
  gpu_declare_read(&cmd, &nv_s13);
  gpu_declare_read(&cmd, &nv_w2);
  gpu_declare_read(&cmd, &nv_s2);
  run_op(&cmd, k_gather, (Buf[]){x, ptok, x_bf}, 3, &dim4, sizeof dim4,
         (dim4 + 31) / 32, npairs, 1, 32, 1, 1);
  run_op(&cmd, k_nv_up_mv, (Buf[]){nv_refs, nv_f13, x, ptok, tiles, h_bf}, 6,
         &mp13, sizeof mp13, (n13 + MV_ROWS_PER_TG - 1) / MV_ROWS_PER_TG, 2, 1,
         MV_THREADS, 1, 1);
  run_op(&cmd, k_nv_up_mm, (Buf[]){nv_refs, nv_f13, x_bf, tiles, h_bf}, 5,
         &mp13, sizeof mp13, (n13 + MM_TILE - 1) / MM_TILE, 2, 1, MM_THREADS, 1,
         1);
  run_op(&cmd, k_nv_dn_mv, (Buf[]){nv_refs, nv_f2, h_bf, pw, tiles, y_pair}, 6,
         &mp2, sizeof mp2, (dim + MV_ROWS_PER_TG - 1) / MV_ROWS_PER_TG, 2, 1,
         MV_THREADS, 1, 1);
  run_op(&cmd, k_nv_dn_mm, (Buf[]){nv_refs, nv_f2, h_bf, pw, tiles, y_pair}, 6,
         &mp2, sizeof mp2, (dim + MM_TILE - 1) / MM_TILE, 2, 1, MM_THREADS, 1,
         1);
  run_op(&cmd, k_comb, (Buf[]){y_pair, tp, y_out}, 3, &mcp, sizeof mcp,
         (dim + 63) / 64, tokens, 1, 64, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float nv_err = 0.0f;
  const float *yop = (const float *)y_out.ptr;
  for (uint32_t t = 0; t < tokens; t++) {
    uint32_t e = t < 3 ? 0 : 1;
    float h_ref[64];
    for (uint32_t j = 0; j < inter; j++) {
      double acc_g = 0.0, acc_u = 0.0;
      for (uint32_t c = 0; c < dim; c++) {
        uint8_t bg = nw13[(e * n13 + 2 * j) * (dim / 2) + c / 2];
        uint8_t bu = nw13[(e * n13 + 2 * j + 1) * (dim / 2) + c / 2];
        float vg = E2M1_TABLE[(c & 1) ? (bg >> E2M1_SHIFT) : (bg & E2M1_MASK)];
        float vu = E2M1_TABLE[(c & 1) ? (bu >> E2M1_SHIFT) : (bu & E2M1_MASK)];
        float sg = e4m3_to_f32(
            ns13[(e * n13 + 2 * j) * (dim / NVFP4_BLOCK) + c / NVFP4_BLOCK]);
        float su =
            e4m3_to_f32(ns13[(e * n13 + 2 * j + 1) * (dim / NVFP4_BLOCK) +
                             c / NVFP4_BLOCK]);
        acc_g += (double)(vg * sg * nf13[e]) * xp[t * dim + c];
        acc_u += (double)(vu * su * nf13[e]) * xp[t * dim + c];
      }
      h_ref[j] =
          cpu_softcapped_swiglu(bf_round((float)acc_g), bf_round((float)acc_u));
    }
    for (uint32_t d = 0; d < dim; d++) {
      double acc = 0.0;
      for (uint32_t j = 0; j < inter; j++) {
        uint8_t b = nw2[(e * dim + d) * (inter / 2) + j / 2];
        float v = E2M1_TABLE[(j & 1) ? (b >> E2M1_SHIFT) : (b & E2M1_MASK)];
        float s = e4m3_to_f32(
            ns2[(e * dim + d) * (inter / NVFP4_BLOCK) + j / NVFP4_BLOCK]);
        acc += (double)(v * s * nf2[e]) * h_ref[j];
      }
      float ref = bf_round(bf_round((float)acc) * pwp[t]);
      nv_err = fmaxf(nv_err, fabsf(yop[t * dim + d] - ref));
    }
  }
  check_err("NVFP4 MoE (mv + mm)", nv_err, TOL_BF16);

  // MXFP8 expert buffers (same 2-tile split: mv for 3 pairs, mm for 11 pairs).
  Buf mx_w13 = gpu_alloc(gpu, slot, (size_t)nexp * n13 * dim);
  Buf mx_s13 = gpu_alloc(gpu, slot, (size_t)nexp * n13 * (dim / MXFP8_BLOCK));
  Buf mx_w2 = gpu_alloc(gpu, slot, (size_t)nexp * dim * inter);
  Buf mx_s2 = gpu_alloc(gpu, slot, (size_t)nexp * dim * (inter / MXFP8_BLOCK));
  Buf mx_refs = gpu_alloc(gpu, slot, (size_t)nexp * sizeof(ExpertRef));

  uint8_t *mw13 = mx_w13.ptr, *ms13 = mx_s13.ptr, *mw2 = mx_w2.ptr,
          *ms2 = mx_s2.ptr;
  for (size_t i = 0; i < mx_w13.size; i++) {
    uint8_t b = (uint8_t)(rng_next(&rng) & 0xFFu);
    mw13[i] = (b & 0x7Fu) == 0x7Fu ? 0x7Eu : b;
  }
  for (size_t i = 0; i < mx_s13.size; i++)
    ms13[i] = (uint8_t)(123u + (rng_next(&rng) % 5u));
  for (size_t i = 0; i < mx_w2.size; i++) {
    uint8_t b = (uint8_t)(rng_next(&rng) & 0xFFu);
    mw2[i] = (b & 0x7Fu) == 0x7Fu ? 0x7Eu : b;
  }
  for (size_t i = 0; i < mx_s2.size; i++)
    ms2[i] = (uint8_t)(123u + (rng_next(&rng) % 5u));
  memset(h_bf.ptr, 0, h_bf.size);
  ExpertRef *mref = (ExpertRef *)mx_refs.ptr;
  for (uint32_t e = 0; e < nexp; e++) {
    mref[e] = (ExpertRef){
        .w13 = mx_w13.address + mx_w13.off + (uint64_t)e * n13 * dim,
        .s13 = mx_s13.address + mx_s13.off +
               (uint64_t)e * n13 * (dim / MXFP8_BLOCK),
        .w2 = mx_w2.address + mx_w2.off + (uint64_t)e * dim * inter,
        .s2 = mx_s2.address + mx_s2.off +
              (uint64_t)e * dim * (inter / MXFP8_BLOCK)};
  }

  cmd = gpu_begin(gpu);
  gpu_declare_read(&cmd, &mx_w13);
  gpu_declare_read(&cmd, &mx_s13);
  gpu_declare_read(&cmd, &mx_w2);
  gpu_declare_read(&cmd, &mx_s2);
  run_op(&cmd, k_mx_up_mv, (Buf[]){mx_refs, x, ptok, tiles, h_bf}, 5, &mp13,
         sizeof mp13, (n13 + MV_ROWS_PER_TG - 1) / MV_ROWS_PER_TG, 2, 1,
         MV_THREADS, 1, 1);
  run_op(&cmd, k_mx_up_mm, (Buf[]){mx_refs, x_bf, tiles, h_bf}, 4, &mp13,
         sizeof mp13, (n13 + MM_TILE - 1) / MM_TILE, 2, 1, MM_THREADS, 1, 1);
  run_op(&cmd, k_mx_dn_mv, (Buf[]){mx_refs, h_bf, pw, tiles, y_pair}, 5, &mp2,
         sizeof mp2, (dim + MV_ROWS_PER_TG - 1) / MV_ROWS_PER_TG, 2, 1,
         MV_THREADS, 1, 1);
  run_op(&cmd, k_mx_dn_mm, (Buf[]){mx_refs, h_bf, pw, tiles, y_pair}, 5, &mp2,
         sizeof mp2, (dim + MM_TILE - 1) / MM_TILE, 2, 1, MM_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){y_pair, tp, y_out}, 3, &mcp, sizeof mcp,
         (dim + 63) / 64, tokens, 1, 64, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float mx_err = 0.0f;
  for (uint32_t t = 0; t < tokens; t++) {
    uint32_t e = t < 3 ? 0 : 1;
    float h_ref[64];
    for (uint32_t j = 0; j < inter; j++) {
      double acc_g = 0.0, acc_u = 0.0;
      for (uint32_t c = 0; c < dim; c++) {
        float vg = e4m3_to_f32(mw13[(e * n13 + 2 * j) * dim + c]);
        float vu = e4m3_to_f32(mw13[(e * n13 + 2 * j + 1) * dim + c]);
        float sg = e8m0_to_f32(
            ms13[(e * n13 + 2 * j) * (dim / MXFP8_BLOCK) + c / MXFP8_BLOCK]);
        float su =
            e8m0_to_f32(ms13[(e * n13 + 2 * j + 1) * (dim / MXFP8_BLOCK) +
                             c / MXFP8_BLOCK]);
        acc_g += (double)(vg * sg) * xp[t * dim + c];
        acc_u += (double)(vu * su) * xp[t * dim + c];
      }
      h_ref[j] =
          cpu_softcapped_swiglu(bf_round((float)acc_g), bf_round((float)acc_u));
    }
    for (uint32_t d = 0; d < dim; d++) {
      double acc = 0.0;
      for (uint32_t j = 0; j < inter; j++) {
        float v = e4m3_to_f32(mw2[(e * dim + d) * inter + j]);
        float s = e8m0_to_f32(
            ms2[(e * dim + d) * (inter / MXFP8_BLOCK) + j / MXFP8_BLOCK]);
        acc += (double)(v * s) * h_ref[j];
      }
      float ref = bf_round(bf_round((float)acc) * pwp[t]);
      mx_err = fmaxf(mx_err, fabsf(yop[t * dim + d] - ref));
    }
  }
  check_err("MXFP8 MoE (mv + mm)", mx_err, TOL_BF16);

  gpu_free(&rlog);
  gpu_free(&rbias);
  gpu_free(&rids);
  gpu_free(&rw);
  gpu_free(&x);
  gpu_free(&x_bf);
  gpu_free(&ptok);
  gpu_free(&pw);
  gpu_free(&tp);
  gpu_free(&tiles);
  gpu_free(&h_bf);
  gpu_free(&y_pair);
  gpu_free(&y_out);
  gpu_free(&nv_w13);
  gpu_free(&nv_s13);
  gpu_free(&nv_f13);
  gpu_free(&nv_w2);
  gpu_free(&nv_s2);
  gpu_free(&nv_f2);
  gpu_free(&nv_refs);
  gpu_free(&mx_w13);
  gpu_free(&mx_s13);
  gpu_free(&mx_w2);
  gpu_free(&mx_s2);
  gpu_free(&mx_refs);
}

// Tests ink2_copy and GPU-side ink2_moe_group tile packing against CPU checks.
static void test_copy_and_moe_group(Gpu *gpu, MemorySlot *slot) {
  int k_copy = gpu_find_kernel(gpu, "ink2_copy");
  int k_group = gpu_find_kernel(gpu, "ink2_moe_group");

  uint32_t rng = 0x51a7b3c9u;
  uint32_t count = 517;
  Buf src = gpu_alloc(gpu, slot, (size_t)count * sizeof(float));
  Buf dst = gpu_alloc(gpu, slot, (size_t)count * sizeof(float));
  float *sp = (float *)src.ptr;
  for (uint32_t i = 0; i < count; i++) sp[i] = rng_f32(&rng);

  uint32_t rows = 12, npairs = rows * TOPK;
  Buf rids = gpu_alloc(gpu, slot, (size_t)npairs * sizeof(uint32_t));
  Buf rw = gpu_alloc(gpu, slot, (size_t)npairs * sizeof(float));
  Buf ptok = gpu_alloc(gpu, slot, (size_t)npairs * sizeof(int));
  Buf pw = gpu_alloc(gpu, slot, (size_t)npairs * sizeof(float));
  Buf tp = gpu_alloc(gpu, slot, (size_t)npairs * sizeof(int));
  Buf tiles = gpu_alloc(gpu, slot, (size_t)npairs * sizeof(MoeTile));

  uint32_t *idp = (uint32_t *)rids.ptr;
  float *rwp = (float *)rw.ptr;
  for (uint32_t r = 0; r < rows; r++) {
    for (uint32_t k = 0; k < TOPK; k++) {
      idp[r * TOPK + k] = (r + k * 7u) % 24u;
      rwp[r * TOPK + k] = 0.25f + 0.05f * (float)k;
    }
  }
  uint32_t m_topk[2] = {rows, TOPK};

  GpuCommandBuffer cmd = gpu_begin(gpu);
  run_op(&cmd, k_copy, (Buf[]){src, dst}, 2, &count, sizeof count,
         (count + ELEM_THREADS - 1) / ELEM_THREADS, 1, 1, ELEM_THREADS, 1, 1);
  run_op(&cmd, k_group, (Buf[]){rids, rw, ptok, pw, tp, tiles}, 6, m_topk,
         sizeof m_topk, 1, 1, 1, ROUTE_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float copy_err = 0.0f;
  const float *dp = (const float *)dst.ptr;
  for (uint32_t i = 0; i < count; i++)
    copy_err = fmaxf(copy_err, fabsf(dp[i] - sp[i]));
  check_err("ink2_copy", copy_err, TOL_F32);

  const MoeTile *tl = (const MoeTile *)tiles.ptr;
  const int *ptp = (const int *)ptok.ptr, *tpp = (const int *)tp.ptr;
  const float *pwp = (const float *)pw.ptr;
  uint32_t covered = 0, pair_exp[128];
  int ok = 1;
  for (uint32_t t = 0; t < npairs; t++) {
    if (tl[t].count == 0) continue;
    if (tl[t].start != covered) ok = 0;
    for (uint32_t j = 0; j < tl[t].count; j++)
      pair_exp[tl[t].start + j] = tl[t].expert;
    covered += tl[t].count;
  }
  if (covered != npairs) ok = 0;
  for (uint32_t p = 0; p < npairs; p++) {
    int slot_idx = tpp[p];
    if (slot_idx < 0 || (uint32_t)slot_idx >= npairs ||
        pair_exp[slot_idx] != idp[p] || ptp[slot_idx] != (int)(p / TOPK) ||
        pwp[slot_idx] != rwp[p])
      ok = 0;
  }
  check(ok, "ink2_moe_group packs tiles and inverse token map");

  gpu_free(&src);
  gpu_free(&dst);
  gpu_free(&rids);
  gpu_free(&rw);
  gpu_free(&ptok);
  gpu_free(&pw);
  gpu_free(&tp);
  gpu_free(&tiles);
}

// Parameters passed to mm_bf16 in src/kernels/kernels.metal.
typedef struct {
  // Active rows, output columns, inner width, BF16 rounding flag and strides.
  uint32_t m, n, k, round, lda, ldy;
} MmBf16Param;

// Tests shared mm_bf16 across multi-tile M/N swizzle boundaries, non-multiple
// M/N shapes, custom strides, NaN tail sentinels, and both rounding modes.
static void test_mm_bf16(Gpu *gpu, MemorySlot *slot) {
  int k_mm = gpu_find_kernel(gpu, "mm_bf16");
  uint32_t rng = 0x71c3d59bu;
  // 131 spans 3 M tiles (64); 1037 spans 17 N tiles (64), crossing two
  // 8-tile L2 swizzle group boundaries; 192 spans 3 K steps (64).
  uint32_t m = 131, n = 1037, k = 192;
  uint32_t lda = k + 16, ldy = n + 11;
  uint32_t m_alloc = m + 13, n_alloc = n + 19;

  Buf w = gpu_alloc(gpu, slot, (size_t)n_alloc * k * sizeof(uint16_t));
  Buf x = gpu_alloc(gpu, slot, (size_t)m_alloc * lda * sizeof(float));
  Buf y0 = gpu_alloc(gpu, slot, (size_t)m_alloc * ldy * sizeof(float));
  Buf y1 = gpu_alloc(gpu, slot, (size_t)m_alloc * ldy * sizeof(float));

  uint16_t *wp = (uint16_t *)w.ptr;
  float *xp = (float *)x.ptr, *y0p = (float *)y0.ptr, *y1p = (float *)y1.ptr;
  for (size_t i = 0; i < (size_t)n_alloc * k; i++) wp[i] = 0x7FC0u;
  for (size_t i = 0; i < (size_t)m_alloc * lda; i++) xp[i] = NAN;
  for (size_t i = 0; i < (size_t)m_alloc * ldy; i++) {
    y0p[i] = -7.5f;
    y1p[i] = -7.5f;
  }
  for (uint32_t r = 0; r < n; r++)
    for (uint32_t c = 0; c < k; c++)
      wp[(size_t)r * k + c] = f32_to_bf16(rng_f32(&rng) * 0.5f);
  for (uint32_t r = 0; r < m; r++)
    for (uint32_t c = 0; c < k; c++)
      xp[(size_t)r * lda + c] = rng_f32(&rng) * 0.5f;

  MmBf16Param p0 = {m, n, k, 0u, lda, ldy};
  MmBf16Param p1 = {m, n, k, 1u, lda, ldy};
  uint32_t tiles_n = (n + MM_BF16_TILE_N - 1u) / MM_BF16_TILE_N;
  uint32_t tiles_m = (m + MM_TILE - 1u) / MM_TILE;

  GpuCommandBuffer cmd = gpu_begin(gpu);
  gpu_select_kernel(&cmd, k_mm);
  gpu_bind_buffer(&cmd, 0, &w, 0);
  gpu_bind_buffer(&cmd, 2, &x, 0);
  gpu_bind_buffer(&cmd, 3, &y0, 0);
  gpu_copy_bytes(&cmd, 4, &p0, sizeof p0);
  gpu_run_kernel(&cmd, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);

  gpu_select_kernel(&cmd, k_mm);
  gpu_bind_buffer(&cmd, 0, &w, 0);
  gpu_bind_buffer(&cmd, 2, &x, 0);
  gpu_bind_buffer(&cmd, 3, &y1, 0);
  gpu_copy_bytes(&cmd, 4, &p1, sizeof p1);
  gpu_run_kernel(&cmd, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float err0 = 0.0f, err1 = 0.0f;
  int pad_ok = 1;
  for (uint32_t r = 0; r < m; r++) {
    for (uint32_t c = 0; c < n; c++) {
      double acc = 0.0;
      for (uint32_t t = 0; t < k; t++) {
        float xv = bf_round(xp[(size_t)r * lda + t]);
        float wv = bf16_to_f32(wp[(size_t)c * k + t]);
        acc += (double)xv * wv;
      }
      float ref0 = (float)acc;
      float ref1 = bf_round(ref0);
      float g0 = y0p[(size_t)r * ldy + c];
      float g1 = y1p[(size_t)r * ldy + c];
      if (!isfinite(g0) || !isfinite(g1)) pad_ok = 0;
      err0 = fmaxf(err0, fabsf(g0 - ref0));
      err1 = fmaxf(err1, fabsf(g1 - ref1));
    }
    for (uint32_t c = n; c < ldy; c++) {
      if (y0p[(size_t)r * ldy + c] != -7.5f ||
          y1p[(size_t)r * ldy + c] != -7.5f)
        pad_ok = 0;
    }
  }
  for (uint32_t r = m; r < m_alloc; r++) {
    for (uint32_t c = 0; c < ldy; c++) {
      if (y0p[(size_t)r * ldy + c] != -7.5f ||
          y1p[(size_t)r * ldy + c] != -7.5f)
        pad_ok = 0;
    }
  }
  check_err("mm_bf16 FP32 output (swizzled odd M/N + NaN tails)", err0,
            TOL_F32);
  check_err("mm_bf16 BF16-rounded output", err1, TOL_BF16);
  check(pad_ok, "mm_bf16 leaves stride padding and out-of-bounds rows intact");

  gpu_free(&w);
  gpu_free(&x);
  gpu_free(&y0);
  gpu_free(&y1);
}

// Tests paged global KV kernels (BF16 prep/prefill/decode, FP8
// prep/dequant/slab-prefill/decode, and batched multi-state paged decode) plus
// copy-on-write fork isolation across multiple 256-token pages.
static void test_paged_global_kv(Gpu *gpu, MemorySlot *slot) {
  int k_prep = gpu_find_kernel(gpu, "ink2_qkvr_prep");
  int k_prep_fp8 = gpu_find_kernel(gpu, "ink2_qkvr_prep_fp8");
  int k_part = gpu_find_kernel(gpu, "ink2_attend_part_rel");
  int k_part_fp8 = gpu_find_kernel(gpu, "ink2_attend_part_fp8_rel");
  int k_comb = gpu_find_kernel(gpu, "ink2_attend_combine");
  int k_pref = gpu_find_kernel(gpu, "ink2_attend_prefill_rel");
  int k_deq = gpu_find_kernel(gpu, "ink2_fp8_dequant_kv");
  int k_slab = gpu_find_kernel(gpu, "ink2_attend_prefill_slab_rel");

  // Span 3 pages of 256 tokens: 530 past + 90 query = 620 positions total,
  // exercising cross-page tiles, non-multiple-of-64 tail, and CoW fork at 512.
  const uint32_t page_tokens = 256, page_shift = 8;
  const uint32_t past = 530, qrows = 90, total = past + qrows;
  const uint32_t q_stride = ((qrows + Q_PAD - 1) / Q_PAD) * Q_PAD;
  const uint32_t nparts = 4;
  const int slice_count = 4;
  const int k_slice = 2, v_slice = 3;

  uint32_t rng = 0x7a6b5c4du;
  Buf q_in = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf k_in = gpu_alloc(gpu, slot, (size_t)qrows * KV_DIM * sizeof(float));
  Buf v_in = gpu_alloc(gpu, slot, (size_t)qrows * KV_DIM * sizeof(float));
  Buf r_in =
      gpu_alloc(gpu, slot, (size_t)qrows * HEADS * D_REL * sizeof(float));
  Buf q_sc = gpu_alloc(gpu, slot, (size_t)Q_DIM * sizeof(float));
  Buf r_sc = gpu_alloc(gpu, slot, (size_t)HEADS * D_REL * sizeof(float));
  Buf rel_proj_t =
      gpu_alloc(gpu, slot, (size_t)REL_EXTENT * D_REL * sizeof(uint16_t));
  Buf q_hm = gpu_alloc(gpu, slot,
                       (size_t)HEADS * q_stride * HEAD_DIM * sizeof(uint16_t));
  Buf r_out =
      gpu_alloc(gpu, slot, (size_t)qrows * HEADS * D_REL * sizeof(float));
  Buf sink = gpu_alloc(gpu, slot, (size_t)qrows * HEADS * sizeof(float));
  Buf gate = gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf part = gpu_alloc(
      gpu, slot, (size_t)qrows * HEADS * nparts * PART_FLOATS * sizeof(float));
  Buf k_flat = gpu_alloc(gpu, slot, (size_t)total * KV_DIM * sizeof(uint16_t));
  Buf v_flat = gpu_alloc(gpu, slot, (size_t)total * KV_DIM * sizeof(uint16_t));
  Buf out_flat_pref =
      gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf out_flat_dec =
      gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf out_paged_pref =
      gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf out_paged_dec =
      gpu_alloc(gpu, slot, (size_t)qrows * Q_DIM * sizeof(float));
  Buf dummy_tgt = gpu_alloc(gpu, slot, 2 * sizeof(KvTarget));

  for (uint32_t i = 0; i < qrows * Q_DIM; i++)
    ((float *)q_in.ptr)[i] = rng_f32(&rng) * 3.0f;
  for (uint32_t i = 0; i < qrows * KV_DIM; i++) {
    ((float *)k_in.ptr)[i] = rng_f32(&rng) * 3.0f;
    ((float *)v_in.ptr)[i] = rng_f32(&rng) * 2.0f;
  }
  for (uint32_t i = 0; i < qrows * HEADS * D_REL; i++)
    ((float *)r_in.ptr)[i] = rng_f32(&rng) * 2.0f;
  for (uint32_t i = 0; i < Q_DIM; i++)
    ((float *)q_sc.ptr)[i] = 0.5f + rng_f32(&rng) * 0.5f;
  for (uint32_t i = 0; i < HEADS * D_REL; i++)
    ((float *)r_sc.ptr)[i] = 0.5f + rng_f32(&rng) * 0.5f;
  for (uint32_t i = 0; i < REL_EXTENT * D_REL; i++)
    ((uint16_t *)rel_proj_t.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);
  for (uint32_t i = 0; i < past * KV_DIM; i++) {
    ((uint16_t *)k_flat.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 1.1f);
    ((uint16_t *)v_flat.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 1.1f);
  }
  for (uint32_t i = 0; i < qrows * HEADS; i++)
    ((float *)sink.ptr)[i] = rng_f32(&rng) * 1.5f;
  for (uint32_t i = 0; i < qrows * Q_DIM; i++)
    ((float *)gate.ptr)[i] = rng_f32(&rng) * 1.5f;

  // Build BF16 paged KV table and copy past rows into slices k_slice/v_slice.
  size_t bf_row_bytes = (size_t)KV_DIM * sizeof(uint16_t);
  size_t bf_slice_bytes = (size_t)page_tokens * bf_row_bytes;
  StateGrowthPolicy tg = {
      .start_cap = 4, .factor = 2, .max_step = 8, .align = 4, .max_cap = 64};
  KvPageLayout bf_layout =
      kv_page_layout_init((int)page_tokens, bf_slice_bytes, slice_count, tg);
  KvPageTable pt_a, pt_b;
  kv_page_table_init(&pt_a, kv_page_backend_gpu(gpu, slot), &bf_layout);
  kv_page_table_init(&pt_b, kv_page_backend_gpu(gpu, slot), &bf_layout);
  check(kv_page_table_prepare_write(&pt_a, 0, (int)total) == 1,
        "paged BF16 table allocates 3 resident Metal pages");
  for (uint32_t pos = 0; pos < past; pos++) {
    uint32_t p = pos >> page_shift, in_p = pos & (page_tokens - 1);
    memcpy((uint8_t *)pt_a.host_ptrs[p] + (size_t)k_slice * bf_slice_bytes +
               (size_t)in_p * bf_row_bytes,
           (const uint8_t *)k_flat.ptr + (size_t)pos * bf_row_bytes,
           bf_row_bytes);
    memcpy((uint8_t *)pt_a.host_ptrs[p] + (size_t)v_slice * bf_slice_bytes +
               (size_t)in_p * bf_row_bytes,
           (const uint8_t *)v_flat.ptr + (size_t)pos * bf_row_bytes,
           bf_row_bytes);
  }
  // Fork pt_b at past (2 shared full pages + 1 private partial boundary page).
  check(kv_page_table_fork(&pt_b, &pt_a, (int)past) == 1,
        "paged GPU table fork succeeds");
  check(pt_b.pages[0] == pt_a.pages[0] && pt_b.pages[1] == pt_a.pages[1] &&
            pt_b.pages[2] != pt_a.pages[2],
        "paged GPU table shares pages 0..1 and isolates boundary page 2");
  check(kv_page_table_prepare_write(&pt_b, (int)past, (int)qrows) == 1,
        "paged GPU fork prepares write for query suffix");

  uint32_t k_off_bf = (uint32_t)((size_t)k_slice * bf_slice_bytes);
  uint32_t v_off_bf = (uint32_t)((size_t)v_slice * bf_slice_bytes);
  uint32_t qt_grid = ((qrows + PREFILL_Q_GROUP - 1) / PREFILL_Q_GROUP) * HEADS;

  QkvrParam qp_flat = {.rows = qrows,
                       .q_stride = q_stride,
                       .pos0 = past,
                       .ring_rows = 0,
                       .is_global = 1,
                       .batched = 0};
  QkvrParam qp_paged = {.rows = qrows,
                        .q_stride = q_stride,
                        .pos0 = past,
                        .ring_rows = 0,
                        .is_global = 1,
                        .batched = 0,
                        .page_shift = page_shift,
                        .k_slice_off = k_off_bf,
                        .v_slice_off = v_off_bf};
  AttendPrefillParam app_flat = {
      .rows = qrows, .q_stride = q_stride, .pos0 = past};
  AttendPrefillParam app_paged = {.rows = qrows,
                                  .q_stride = q_stride,
                                  .pos0 = past,
                                  .page_shift = page_shift,
                                  .k_slice_off = k_off_bf,
                                  .v_slice_off = v_off_bf};
  AttendDecodeParam adp_flat = {.rows = qrows,
                                .q_stride = q_stride,
                                .pos0 = past,
                                .nparts = nparts,
                                .part_stride = nparts};
  AttendDecodeParam adp_paged = {.rows = qrows,
                                 .q_stride = q_stride,
                                 .pos0 = past,
                                 .nparts = nparts,
                                 .part_stride = nparts,
                                 .page_shift = page_shift,
                                 .k_slice_off = k_off_bf,
                                 .v_slice_off = v_off_bf};

  GpuCommandBuffer cmd = gpu_begin(gpu);
  // Flat reference
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, k_flat, v_flat,
                 r_out, dummy_tgt},
         11, &qp_flat, sizeof qp_flat, QKVR_HEADS, qrows, 1, QKVR_THREADS, 1,
         1);
  run_op(&cmd, k_pref,
         (Buf[]){q_hm, k_flat, v_flat, r_out, rel_proj_t, sink, gate,
                 out_flat_pref},
         8, &app_flat, sizeof app_flat, qt_grid, 1, 1, PREFILL_THREADS, 1, 1);
  run_op(&cmd, k_part,
         (Buf[]){q_hm, k_flat, v_flat, r_out, rel_proj_t, dummy_tgt, part}, 7,
         &adp_flat, sizeof adp_flat, KV_HEADS, nparts, qrows, DECODE_THREADS, 1,
         1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_flat_dec}, 4, &adp_flat,
         sizeof adp_flat, HEADS, qrows, 1, COMBINE_THREADS, 1, 1);
  // Paged forked state pt_b
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, pt_b.gpu_addrs,
                 pt_b.gpu_addrs, r_out, dummy_tgt},
         11, &qp_paged, sizeof qp_paged, QKVR_HEADS, qrows, 1, QKVR_THREADS, 1,
         1);
  run_op(&cmd, k_pref,
         (Buf[]){q_hm, pt_b.gpu_addrs, pt_b.gpu_addrs, r_out, rel_proj_t, sink,
                 gate, out_paged_pref},
         8, &app_paged, sizeof app_paged, qt_grid, 1, 1, PREFILL_THREADS, 1, 1);
  run_op(&cmd, k_part,
         (Buf[]){q_hm, pt_b.gpu_addrs, pt_b.gpu_addrs, r_out, rel_proj_t,
                 dummy_tgt, part},
         7, &adp_paged, sizeof adp_paged, KV_HEADS, nparts, qrows,
         DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_paged_dec}, 4, &adp_paged,
         sizeof adp_paged, HEADS, qrows, 1, COMBINE_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float pref_diff = 0.0f, dec_diff = 0.0f;
  for (uint32_t i = 0; i < qrows * Q_DIM; i++) {
    pref_diff = fmaxf(pref_diff, fabsf(((float *)out_flat_pref.ptr)[i] -
                                       ((float *)out_paged_pref.ptr)[i]));
    dec_diff = fmaxf(dec_diff, fabsf(((float *)out_flat_dec.ptr)[i] -
                                     ((float *)out_paged_dec.ptr)[i]));
  }
  check_err("paged BF16 prefill matches flat bit-exact", pref_diff, 1e-6f);
  check_err("paged BF16 decode matches flat bit-exact", dec_diff, 1e-6f);

  // Batched 2-state paged BF16 decode (row 0 = pt_b at past+1, row 1 = pt_b at
  // past+5): must match single-state paged decode bit-for-bit.
  KvTarget *kt = (KvTarget *)dummy_tgt.ptr;
  uint64_t ga_b = pt_b.gpu_addrs.address + pt_b.gpu_addrs.off;
  kt[0] = (KvTarget){.k = ga_b, .v = ga_b, .pos = past, .ring_rows = 0};
  kt[1] = (KvTarget){.k = ga_b, .v = ga_b, .pos = past + 1, .ring_rows = 0};
  AttendDecodeParam badp = {.rows = 2,
                            .q_stride = q_stride,
                            .pos0 = 0,
                            .nparts = nparts,
                            .part_stride = nparts,
                            .batched = 1,
                            .page_shift = page_shift,
                            .k_slice_off = k_off_bf,
                            .v_slice_off = v_off_bf};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_part,
         (Buf[]){q_hm, pt_b.gpu_addrs, pt_b.gpu_addrs, r_out, rel_proj_t,
                 dummy_tgt, part},
         7, &badp, sizeof badp, KV_HEADS, nparts, 2, DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_flat_dec}, 4, &badp,
         sizeof badp, HEADS, 2, 1, COMBINE_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float bdiff = 0.0f;
  for (uint32_t i = 0; i < 2 * Q_DIM; i++)
    bdiff = fmaxf(bdiff, fabsf(((float *)out_flat_dec.ptr)[i] -
                               ((float *)out_paged_dec.ptr)[i]));
  check_err("paged BF16 batched decode matches single-state", bdiff, 1e-6f);

  // FP8 paged KV test: prep, multi-slab dequant+prefill, and decode vs flat.
  size_t fp8_slice_bytes = (size_t)page_tokens * FP8_KV_ROW_BYTES;
  KvPageLayout fp8_layout =
      kv_page_layout_init((int)page_tokens, fp8_slice_bytes, slice_count, tg);
  KvPageTable pt_fp8;
  kv_page_table_init(&pt_fp8, kv_page_backend_gpu(gpu, slot), &fp8_layout);
  check(kv_page_table_prepare_write(&pt_fp8, 0, (int)total) == 1,
        "paged FP8 table allocates 3 resident Metal pages");
  Buf k_fp8_flat = gpu_alloc(gpu, slot, (size_t)total * FP8_KV_ROW_BYTES);
  Buf v_fp8_flat = gpu_alloc(gpu, slot, (size_t)total * FP8_KV_ROW_BYTES);
  Buf deq_k = gpu_alloc(gpu, slot, (size_t)512 * KV_DIM * sizeof(uint16_t));
  Buf deq_v = gpu_alloc(gpu, slot, (size_t)512 * KV_DIM * sizeof(uint16_t));
  Buf slab_ml = gpu_alloc(gpu, slot, (size_t)qrows * HEADS * 2 * sizeof(float));
  for (uint32_t j = 0; j < past; j++) {
    for (uint32_t kh = 0; kh < KV_HEADS; kh++) {
      float khv[HEAD_DIM], vhv[HEAD_DIM];
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        khv[d] = bf16_to_f32(
            ((uint16_t *)k_flat.ptr)[(size_t)j * KV_DIM + kh * HEAD_DIM + d]);
        vhv[d] = bf16_to_f32(
            ((uint16_t *)v_flat.ptr)[(size_t)j * KV_DIM + kh * HEAD_DIM + d]);
      }
      fp8_kv_pack_head((uint8_t *)k_fp8_flat.ptr, j, kh, khv);
      fp8_kv_pack_head((uint8_t *)v_fp8_flat.ptr, j, kh, vhv);
    }
    uint32_t p = j >> page_shift, in_p = j & (page_tokens - 1);
    memcpy((uint8_t *)pt_fp8.host_ptrs[p] + (size_t)k_slice * fp8_slice_bytes +
               (size_t)in_p * FP8_KV_ROW_BYTES,
           (const uint8_t *)k_fp8_flat.ptr + (size_t)j * FP8_KV_ROW_BYTES,
           FP8_KV_ROW_BYTES);
    memcpy((uint8_t *)pt_fp8.host_ptrs[p] + (size_t)v_slice * fp8_slice_bytes +
               (size_t)in_p * FP8_KV_ROW_BYTES,
           (const uint8_t *)v_fp8_flat.ptr + (size_t)j * FP8_KV_ROW_BYTES,
           FP8_KV_ROW_BYTES);
  }
  uint32_t k_off_fp8 = (uint32_t)((size_t)k_slice * fp8_slice_bytes);
  uint32_t v_off_fp8 = (uint32_t)((size_t)v_slice * fp8_slice_bytes);
  qp_paged.k_slice_off = k_off_fp8;
  qp_paged.v_slice_off = v_off_fp8;
  adp_paged.k_slice_off = k_off_fp8;
  adp_paged.v_slice_off = v_off_fp8;

  cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep_fp8,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, k_fp8_flat,
                 v_fp8_flat, r_out, dummy_tgt},
         11, &qp_flat, sizeof qp_flat, QKVR_HEADS, qrows, 1, QKVR_THREADS, 1,
         1);
  run_op(
      &cmd, k_part_fp8,
      (Buf[]){q_hm, k_fp8_flat, v_fp8_flat, r_out, rel_proj_t, dummy_tgt, part},
      7, &adp_flat, sizeof adp_flat, KV_HEADS, nparts, qrows, DECODE_THREADS, 1,
      1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_flat_dec}, 4, &adp_flat,
         sizeof adp_flat, HEADS, qrows, 1, COMBINE_THREADS, 1, 1);
  run_op(&cmd, k_prep_fp8,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, pt_fp8.gpu_addrs,
                 pt_fp8.gpu_addrs, r_out, dummy_tgt},
         11, &qp_paged, sizeof qp_paged, QKVR_HEADS, qrows, 1, QKVR_THREADS, 1,
         1);
  run_op(&cmd, k_part_fp8,
         (Buf[]){q_hm, pt_fp8.gpu_addrs, pt_fp8.gpu_addrs, r_out, rel_proj_t,
                 dummy_tgt, part},
         7, &adp_paged, sizeof adp_paged, KV_HEADS, nparts, qrows,
         DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_paged_dec}, 4, &adp_paged,
         sizeof adp_paged, HEADS, qrows, 1, COMBINE_THREADS, 1, 1);
  // Two-slab FP8 dequant from paged KV (320 + 300 = 620, crossing pages 0..2).
  uint32_t slabs[2][2] = {{0, 320}, {320, total - 320}};
  for (int si = 0; si < 2; si++) {
    Fp8DequantParam dp = {slabs[si][0], slabs[si][1], page_shift, k_off_fp8,
                          v_off_fp8};
    AttendSlabParam sp = {qrows,
                          q_stride,
                          past,
                          slabs[si][0],
                          slabs[si][1],
                          si == 0 ? 1u : 0u,
                          si == 1 ? 1u : 0u};
    run_op(&cmd, k_deq,
           (Buf[]){pt_fp8.gpu_addrs, pt_fp8.gpu_addrs, deq_k, deq_v}, 4, &dp,
           sizeof dp, slabs[si][1], 1, 1, ROW_THREADS, 1, 1);
    run_op(&cmd, k_slab,
           (Buf[]){q_hm, deq_k, deq_v, r_out, rel_proj_t, sink, gate,
                   out_paged_pref, slab_ml},
           9, &sp, sizeof sp, qt_grid, 1, 1, PREFILL_THREADS, 1, 1);
  }
  gpu_commit(&cmd);
  gpu_sync(gpu);

  float fp8_dec_diff = 0.0f, fp8_pref_diff = 0.0f;
  for (uint32_t i = 0; i < qrows * Q_DIM; i++) {
    fp8_dec_diff = fmaxf(fp8_dec_diff, fabsf(((float *)out_flat_dec.ptr)[i] -
                                             ((float *)out_paged_dec.ptr)[i]));
    fp8_pref_diff =
        fmaxf(fp8_pref_diff, fabsf(((float *)out_paged_dec.ptr)[i] -
                                   ((float *)out_paged_pref.ptr)[i]));
  }
  check_err("paged FP8 decode matches flat bit-exact", fp8_dec_diff, 1e-6f);
  check_err("paged FP8 slab prefill matches paged decode", fp8_pref_diff,
            TOL_ATTN);

  // Replay skip_kv check: global ink2_qkvr_prep and ink2_qkvr_prep_fp8 with
  // skip_kv = 1 must emit bit-exact Q and R while leaving paged K/V untouched.
  Buf q_ref = gpu_alloc(gpu, slot, (size_t)HEADS * q_stride * HEAD_DIM * 2);
  Buf r_ref =
      gpu_alloc(gpu, slot, (size_t)qrows * HEADS * D_REL * sizeof(float));
  uint8_t *bf_page0 = xmalloc(bf_layout.page_bytes);
  uint8_t *fp8_page0 = xmalloc(fp8_layout.page_bytes);
  memcpy(bf_page0, pt_b.host_ptrs[0], bf_layout.page_bytes);
  memcpy(fp8_page0, pt_fp8.host_ptrs[0], fp8_layout.page_bytes);
  QkvrParam qp_ref = {.rows = qrows,
                      .q_stride = q_stride,
                      .pos0 = 0,
                      .ring_rows = 0,
                      .is_global = 1,
                      .batched = 0};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_ref, k_flat, v_flat,
                 r_ref, dummy_tgt},
         11, &qp_ref, sizeof qp_ref, QKVR_HEADS, qrows, 1, QKVR_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  for (uint32_t i = 0; i < qrows * KV_DIM; i++) {
    ((float *)k_in.ptr)[i] = 99.0f;
    ((float *)v_in.ptr)[i] = -99.0f;
  }
  QkvrParam qp_skip_bf = {.rows = qrows,
                          .q_stride = q_stride,
                          .pos0 = 0,
                          .ring_rows = 0,
                          .is_global = 1,
                          .batched = 0,
                          .page_shift = page_shift,
                          .k_slice_off = k_off_bf,
                          .v_slice_off = v_off_bf,
                          .skip_kv = 1};
  QkvrParam qp_skip_fp8 = qp_skip_bf;
  qp_skip_fp8.k_slice_off = k_off_fp8;
  qp_skip_fp8.v_slice_off = v_off_fp8;
  size_t r_bytes = (size_t)qrows * HEADS * D_REL * sizeof(float);
  memset(q_hm.ptr, 0, (size_t)HEADS * q_stride * HEAD_DIM * 2);
  memset(r_out.ptr, 0, r_bytes);
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, pt_b.gpu_addrs,
                 pt_b.gpu_addrs, r_out, dummy_tgt},
         11, &qp_skip_bf, sizeof qp_skip_bf, QKVR_HEADS, qrows, 1, QKVR_THREADS,
         1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  check(memcmp(q_hm.ptr, q_ref.ptr, (size_t)HEADS * q_stride * HEAD_DIM * 2) ==
                0 &&
            memcmp(r_out.ptr, r_ref.ptr, r_bytes) == 0 &&
            memcmp(pt_b.host_ptrs[0], bf_page0, bf_layout.page_bytes) == 0,
        "ink2_qkvr_prep with skip_kv keeps BF16 global KV untouched");
  memset(q_hm.ptr, 0, (size_t)HEADS * q_stride * HEAD_DIM * 2);
  memset(r_out.ptr, 0, r_bytes);
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_prep_fp8,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, pt_fp8.gpu_addrs,
                 pt_fp8.gpu_addrs, r_out, dummy_tgt},
         11, &qp_skip_fp8, sizeof qp_skip_fp8, QKVR_HEADS, qrows, 1,
         QKVR_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  check(memcmp(q_hm.ptr, q_ref.ptr, (size_t)HEADS * q_stride * HEAD_DIM * 2) ==
                0 &&
            memcmp(r_out.ptr, r_ref.ptr, r_bytes) == 0 &&
            memcmp(pt_fp8.host_ptrs[0], fp8_page0, fp8_layout.page_bytes) == 0,
        "ink2_qkvr_prep_fp8 with skip_kv keeps FP8 global KV untouched");
  free(bf_page0);
  free(fp8_page0);
  gpu_free(&q_ref);
  gpu_free(&r_ref);

  kv_page_table_free(&pt_a);
  kv_page_table_free(&pt_b);
  kv_page_table_free(&pt_fp8);
  gpu_free(&k_fp8_flat);
  gpu_free(&v_fp8_flat);
  gpu_free(&deq_k);
  gpu_free(&deq_v);
  gpu_free(&slab_ml);
  gpu_free(&q_in);
  gpu_free(&k_in);
  gpu_free(&v_in);
  gpu_free(&r_in);
  gpu_free(&q_sc);
  gpu_free(&r_sc);
  gpu_free(&rel_proj_t);
  gpu_free(&q_hm);
  gpu_free(&r_out);
  gpu_free(&sink);
  gpu_free(&gate);
  gpu_free(&part);
  gpu_free(&k_flat);
  gpu_free(&v_flat);
  gpu_free(&out_flat_pref);
  gpu_free(&out_flat_dec);
  gpu_free(&out_paged_pref);
  gpu_free(&out_paged_dec);
  gpu_free(&dummy_tgt);
}

// Tests the packed projections (qgrs, kv_dual, kv_dyn), multi-row shared-KV
// attention (BF16 and FP8), indirect MoE grouping, fused post-MLP combine +
// sconv + add, and loop reset copy kernels.
static void test_decode_verify_kernels(Gpu *gpu, MemorySlot *slot) {
  int k_qgrs_mv = gpu_find_kernel(gpu, "ink2_qgrs_mv");
  int k_qgrs_mvm = gpu_find_kernel(gpu, "ink2_qgrs_mvm");
  int k_qgrs_mm = gpu_find_kernel(gpu, "ink2_qgrs_mm");
  int k_kv_dual = gpu_find_kernel(gpu, "ink2_kv_dual_mvm");
  int k_kv_dyn_mvm = gpu_find_kernel(gpu, "ink2_kv_dyn_mvm");
  int k_kv_dyn_mm = gpu_find_kernel(gpu, "ink2_kv_dyn_mm");
  int k_ind = gpu_find_kernel(gpu, "ink2_moe_group_indirect");
  int k_sconv_add = gpu_find_kernel(gpu, "ink2_sconv_static_add");
  int k_loop_copy = gpu_find_kernel(gpu, "ink2_loop_reset_copy");
  int k_part = gpu_find_kernel(gpu, "ink2_attend_part_rel");
  int k_part_m = gpu_find_kernel(gpu, "ink2_attend_part_rel_multi");
  int k_part_fp8 = gpu_find_kernel(gpu, "ink2_attend_part_fp8_rel");
  int k_part_fp8_m = gpu_find_kernel(gpu, "ink2_attend_part_fp8_rel_multi");
  int k_comb = gpu_find_kernel(gpu, "ink2_attend_combine");

  uint32_t rng = 0x2468ace1u;
  constexpr uint32_t k_dim = 256;
  constexpr uint32_t r_dim = HEADS * D_REL;
  constexpr uint32_t qgrs_rows = 2 * Q_DIM + r_dim + HEADS;
  constexpr uint32_t dyn_dim = KV_HEADS * SCONV_K;
  constexpr uint32_t kv_dyn_rows = KV_DIM + dyn_dim;
  constexpr uint32_t max_m = 10;

  // 1. Packed qgrs (mv m=1, mvm m=5, mm m=10) + kv_dual + kv_dyn.
  Buf w_qgrs =
      gpu_alloc(gpu, slot, (size_t)qgrs_rows * k_dim * sizeof(uint16_t));
  Buf w_k =
      gpu_alloc(gpu, slot, (size_t)kv_dyn_rows * k_dim * sizeof(uint16_t));
  Buf w_v = gpu_alloc(gpu, slot, (size_t)KV_DIM * k_dim * sizeof(uint16_t));
  Buf x0 = gpu_alloc(gpu, slot, (size_t)max_m * k_dim * sizeof(float));
  Buf x1 = gpu_alloc(gpu, slot, (size_t)max_m * k_dim * sizeof(float));
  Buf yq = gpu_alloc(gpu, slot, (size_t)max_m * Q_DIM * sizeof(float));
  Buf yg = gpu_alloc(gpu, slot, (size_t)max_m * Q_DIM * sizeof(float));
  Buf yr = gpu_alloc(gpu, slot, (size_t)max_m * r_dim * sizeof(float));
  Buf ys = gpu_alloc(gpu, slot, (size_t)max_m * HEADS * sizeof(float));
  Buf yk = gpu_alloc(gpu, slot, (size_t)max_m * KV_DIM * sizeof(float));
  Buf yv = gpu_alloc(gpu, slot, (size_t)max_m * KV_DIM * sizeof(float));
  Buf yd = gpu_alloc(gpu, slot, (size_t)max_m * dyn_dim * sizeof(float));

  for (size_t i = 0; i < (size_t)qgrs_rows * k_dim; i++)
    ((uint16_t *)w_qgrs.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);
  for (size_t i = 0; i < (size_t)kv_dyn_rows * k_dim; i++)
    ((uint16_t *)w_k.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);
  for (size_t i = 0; i < (size_t)KV_DIM * k_dim; i++)
    ((uint16_t *)w_v.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);
  for (size_t i = 0; i < (size_t)max_m * k_dim; i++) {
    ((float *)x0.ptr)[i] = rng_f32(&rng) * 0.5f;
    ((float *)x1.ptr)[i] = rng_f32(&rng) * 0.5f;
  }

  uint32_t m_list[3] = {1, 5, max_m};
  for (int mi = 0; mi < 3; mi++) {
    uint32_t m = m_list[mi];
    GpuCommandBuffer cmd = gpu_begin(gpu);
    if (m == 1) {
      uint32_t kp = k_dim;
      run_op(&cmd, k_qgrs_mv, (Buf[]){w_qgrs, x0, yq, yg, yr, ys}, 6, &kp,
             sizeof kp, (qgrs_rows + 31) / 32, 1, 1, 256, 1, 1);
    } else if (m <= 8) {
      uint32_t mk[2] = {m, k_dim};
      run_op(&cmd, k_qgrs_mvm, (Buf[]){w_qgrs, x0, yq, yg, yr, ys}, 6, mk,
             sizeof mk, (qgrs_rows + 31) / 32, 1, 1, 256, 1, 1);
    } else {
      uint32_t mk[2] = {m, k_dim};
      run_op(&cmd, k_qgrs_mm, (Buf[]){w_qgrs, x0, yq, yg, yr, ys}, 6, mk,
             sizeof mk, ((qgrs_rows + 63) / 64) * ((m + 63) / 64), 1, 1, 128, 1,
             1);
    }
    gpu_commit(&cmd);
    gpu_sync(gpu);

    float err = 0.0f;
    const uint16_t *wp = (const uint16_t *)w_qgrs.ptr;
    const float *xp = (const float *)x0.ptr;
    uint32_t sample_cols[4] = {0, Q_DIM - 1, Q_DIM + 3, 2 * Q_DIM + r_dim + 17};
    for (uint32_t r = 0; r < m; r++) {
      for (int si = 0; si < 4; si++) {
        uint32_t col = sample_cols[si];
        float s = 0.0f;
        for (uint32_t j = 0; j < k_dim; j++)
          s += bf16_to_f32(wp[(size_t)col * k_dim + j]) *
               xp[(size_t)r * k_dim + j];
        float ref = bf_round(s);
        float got;
        if (col < Q_DIM)
          got = ((const float *)yq.ptr)[(size_t)r * Q_DIM + col];
        else if (col < 2 * Q_DIM)
          got = ((const float *)yg.ptr)[(size_t)r * Q_DIM + (col - Q_DIM)];
        else if (col < 2 * Q_DIM + r_dim)
          got = ((const float *)yr.ptr)[(size_t)r * r_dim + (col - 2 * Q_DIM)];
        else
          got = ((const float *)
                     ys.ptr)[(size_t)r * HEADS + (col - 2 * Q_DIM - r_dim)];
        err = fmaxf(err, fabsf(got - ref));
      }
    }
    check_err(m == 1 ? "ink2_qgrs_mv"
                     : (m <= 8 ? "ink2_qgrs_mvm" : "ink2_qgrs_mm"),
              err, 0.03f);
  }

  // Test kv_dual_mvm (m=5) and kv_dyn_mvm (m=5) + kv_dyn_mm (m=10).
  typedef struct {
    uint32_t n, k, group_rows, group_k, round, split;
    uint32_t m, lda, ldy;
  } MvmLocal;

  MvmLocal dp = {KV_DIM, k_dim, KV_DIM, 0, 1, 1, 5, k_dim, KV_DIM};
  MvmLocal dyp = {kv_dyn_rows, k_dim, kv_dyn_rows, 0, 1, 1, 5, k_dim, KV_DIM};
  GpuCommandBuffer cmd = gpu_begin(gpu);
  run_op(&cmd, k_kv_dual, (Buf[]){w_k, w_v, x0, x1, yk, yv}, 6, &dp, sizeof dp,
         (KV_DIM + 31) / 32, 2, 1, 256, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float dual_err = 0.0f;
  for (uint32_t r = 0; r < 5; r++) {
    for (uint32_t c = 0; c < KV_DIM; c += 127) {
      float sk = 0.0f, sv = 0.0f;
      for (uint32_t j = 0; j < k_dim; j++) {
        sk += bf16_to_f32(((const uint16_t *)w_k.ptr)[(size_t)c * k_dim + j]) *
              ((const float *)x0.ptr)[(size_t)r * k_dim + j];
        sv += bf16_to_f32(((const uint16_t *)w_v.ptr)[(size_t)c * k_dim + j]) *
              ((const float *)x1.ptr)[(size_t)r * k_dim + j];
      }
      dual_err = fmaxf(dual_err,
                       fabsf(((const float *)yk.ptr)[(size_t)r * KV_DIM + c] -
                             bf_round(sk)));
      dual_err = fmaxf(dual_err,
                       fabsf(((const float *)yv.ptr)[(size_t)r * KV_DIM + c] -
                             bf_round(sv)));
    }
  }
  check_err("ink2_kv_dual_mvm", dual_err, 0.03f);

  uint32_t dyn_mk[2] = {max_m, k_dim};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_kv_dyn_mvm, (Buf[]){w_k, x0, yk, yd}, 4, &dyp, sizeof dyp,
         (kv_dyn_rows + 31) / 32, 1, 1, 256, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float dyn_err = 0.0f;
  for (uint32_t r = 0; r < 5; r++) {
    for (uint32_t c = 0; c < dyn_dim; c += 7) {
      float s = 0.0f;
      for (uint32_t j = 0; j < k_dim; j++)
        s += bf16_to_f32((
                 (const uint16_t *)w_k.ptr)[(size_t)(KV_DIM + c) * k_dim + j]) *
             ((const float *)x0.ptr)[(size_t)r * k_dim + j];
      dyn_err = fmaxf(dyn_err,
                      fabsf(((const float *)yd.ptr)[(size_t)r * dyn_dim + c] -
                            bf_round(s)));
    }
  }
  check_err("ink2_kv_dyn_mvm", dyn_err, 0.03f);

  cmd = gpu_begin(gpu);
  run_op(&cmd, k_kv_dyn_mm, (Buf[]){w_k, x0, yk, yd}, 4, dyn_mk, sizeof dyn_mk,
         ((kv_dyn_rows + 63) / 64) * ((max_m + 63) / 64), 1, 1, 128, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float dyn_mm_err = 0.0f;
  for (uint32_t r = 0; r < max_m; r++) {
    for (uint32_t c = 0; c < dyn_dim; c += 7) {
      float s = 0.0f;
      for (uint32_t j = 0; j < k_dim; j++)
        s += bf16_to_f32((
                 (const uint16_t *)w_k.ptr)[(size_t)(KV_DIM + c) * k_dim + j]) *
             ((const float *)x0.ptr)[(size_t)r * k_dim + j];
      dyn_mm_err = fmaxf(
          dyn_mm_err, fabsf(((const float *)yd.ptr)[(size_t)r * dyn_dim + c] -
                            bf_round(s)));
    }
  }
  check_err("ink2_kv_dyn_mm", dyn_mm_err, 0.03f);

  // 2. ink2_moe_group_indirect with 12 rows (96 pairs, hitting both mv and mm).
  typedef struct {
    uint32_t rows, topk, gx13_mv, gx2_mv, gx13_mm, gx2_mm, gx_gather;
  } MoeIndParamLocal;

  uint32_t ind_rows = 12, npairs = ind_rows * TOPK;
  Buf rids = gpu_alloc(gpu, slot, npairs * sizeof(uint32_t));
  Buf rw = gpu_alloc(gpu, slot, npairs * sizeof(float));
  Buf ptok = gpu_alloc(gpu, slot, npairs * sizeof(int32_t));
  Buf pw = gpu_alloc(gpu, slot, npairs * sizeof(float));
  Buf tp = gpu_alloc(gpu, slot, npairs * sizeof(int32_t));
  Buf mv_t = gpu_alloc(gpu, slot, EXPERTS * sizeof(MoeTile));
  Buf mm_t = gpu_alloc(gpu, slot, EXPERTS * sizeof(MoeTile));
  Buf ind_b = gpu_alloc(gpu, slot, 15 * sizeof(uint32_t));
  for (uint32_t r = 0; r < ind_rows; r++) {
    for (uint32_t k = 0; k < TOPK; k++) {
      // Expert 0 appears on all 12 rows (mm tile); others have <= 8 rows (mv).
      uint32_t e = (k == 0) ? 0u : (1u + ((r * 7u + k) % 30u));
      ((uint32_t *)rids.ptr)[r * TOPK + k] = e;
      ((float *)rw.ptr)[r * TOPK + k] = 0.1f * (float)(k + 1);
    }
  }
  MoeIndParamLocal gip = {ind_rows, TOPK, 72, 72, 36, 36, 18};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_ind, (Buf[]){rids, rw, ptok, pw, tp, mv_t, mm_t, ind_b}, 8,
         &gip, sizeof gip, 1, 1, 1, 128, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  const uint32_t *indp = (const uint32_t *)ind_b.ptr;
  check(indp[0] == 72 && indp[1] > 0 && indp[2] == 1 && indp[9] == 36 &&
            indp[10] == 1 && indp[11] == 1 && indp[6] == 18 &&
            indp[7] == npairs && ((const MoeTile *)mm_t.ptr)[0].expert == 0 &&
            ((const MoeTile *)mm_t.ptr)[0].count == ind_rows,
        "ink2_moe_group_indirect splits mv/mm tiles and writes dispatch args");

  // 3. Multi-row shared-KV attention (BF16 and FP8) vs single-row partition.
  uint32_t m_rows = 7, pos0 = WINDOW - 2, nparts = 4;
  uint32_t q_stride = Q_PAD;
  uint32_t ring_rows = WINDOW + 16;
  Buf q_hm = gpu_alloc(gpu, slot, (size_t)HEADS * q_stride * HEAD_DIM * 2);
  Buf k_bf = gpu_alloc(gpu, slot, (size_t)ring_rows * KV_DIM * 2);
  Buf v_bf = gpu_alloc(gpu, slot, (size_t)ring_rows * KV_DIM * 2);
  Buf k_f8 = gpu_alloc(gpu, slot, (size_t)ring_rows * FP8_KV_ROW_BYTES);
  Buf v_f8 = gpu_alloc(gpu, slot, (size_t)ring_rows * FP8_KV_ROW_BYTES);
  Buf r_out = gpu_alloc(gpu, slot, (size_t)m_rows * r_dim * sizeof(float));
  Buf rel_t = gpu_alloc(gpu, slot, (size_t)REL_EXTENT * D_REL * 2);
  Buf sink = gpu_alloc(gpu, slot, (size_t)m_rows * HEADS * sizeof(float));
  Buf gate = gpu_alloc(gpu, slot, (size_t)m_rows * Q_DIM * sizeof(float));
  Buf part = gpu_alloc(
      gpu, slot, (size_t)m_rows * HEADS * nparts * PART_FLOATS * sizeof(float));
  Buf out_ref = gpu_alloc(gpu, slot, (size_t)m_rows * Q_DIM * sizeof(float));
  Buf out_mul = gpu_alloc(gpu, slot, (size_t)m_rows * Q_DIM * sizeof(float));
  Buf dummy_t = gpu_alloc(gpu, slot, sizeof(KvTarget));
  for (size_t i = 0; i < (size_t)HEADS * q_stride * HEAD_DIM; i++)
    ((uint16_t *)q_hm.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.4f);
  for (uint32_t row = 0; row < ring_rows; row++) {
    for (uint32_t kh = 0; kh < KV_HEADS; kh++) {
      float khv[HEAD_DIM], vhv[HEAD_DIM];
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        khv[d] = bf_round(rng_f32(&rng) * 0.4f);
        vhv[d] = bf_round(rng_f32(&rng) * 0.4f);
        ((uint16_t *)k_bf.ptr)[(size_t)row * KV_DIM + kh * HEAD_DIM + d] =
            f32_to_bf16(khv[d]);
        ((uint16_t *)v_bf.ptr)[(size_t)row * KV_DIM + kh * HEAD_DIM + d] =
            f32_to_bf16(vhv[d]);
      }
      fp8_kv_pack_head((uint8_t *)k_f8.ptr, row, kh, khv);
      fp8_kv_pack_head((uint8_t *)v_f8.ptr, row, kh, vhv);
    }
  }
  for (size_t i = 0; i < (size_t)m_rows * r_dim; i++)
    ((float *)r_out.ptr)[i] = rng_f32(&rng) * 0.3f;
  for (size_t i = 0; i < (size_t)REL_EXTENT * D_REL; i++)
    ((uint16_t *)rel_t.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);
  for (size_t i = 0; i < (size_t)m_rows * HEADS; i++)
    ((float *)sink.ptr)[i] = rng_f32(&rng);
  for (size_t i = 0; i < (size_t)m_rows * Q_DIM; i++)
    ((float *)gate.ptr)[i] = rng_f32(&rng);

  AttendDecodeParam adp = {m_rows, q_stride, pos0, ring_rows, WINDOW, nparts,
                           nparts, 0,        0,    0,         0};
  uint32_t row_chunks = (m_rows + 3u) / 4u;
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_part, (Buf[]){q_hm, k_bf, v_bf, r_out, rel_t, dummy_t, part},
         7, &adp, sizeof adp, KV_HEADS, nparts, m_rows, DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_ref}, 4, &adp, sizeof adp,
         HEADS, m_rows, 1, COMBINE_THREADS, 1, 1);
  run_op(&cmd, k_part_m, (Buf[]){q_hm, k_bf, v_bf, r_out, rel_t, part}, 6, &adp,
         sizeof adp, HEADS * row_chunks, nparts, 1, DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_mul}, 4, &adp, sizeof adp,
         HEADS, m_rows, 1, COMBINE_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float m_bf_err = 0.0f;
  for (size_t i = 0; i < (size_t)m_rows * Q_DIM; i++)
    m_bf_err = fmaxf(m_bf_err, fabsf(((const float *)out_ref.ptr)[i] -
                                     ((const float *)out_mul.ptr)[i]));
  check_err("ink2_attend_part_rel_multi (window wrap)", m_bf_err, 0.005f);

  cmd = gpu_begin(gpu);
  run_op(&cmd, k_part_fp8,
         (Buf[]){q_hm, k_f8, v_f8, r_out, rel_t, dummy_t, part}, 7, &adp,
         sizeof adp, KV_HEADS, nparts, m_rows, DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_ref}, 4, &adp, sizeof adp,
         HEADS, m_rows, 1, COMBINE_THREADS, 1, 1);
  run_op(&cmd, k_part_fp8_m, (Buf[]){q_hm, k_f8, v_f8, r_out, rel_t, part}, 6,
         &adp, sizeof adp, HEADS * row_chunks, nparts, 1, DECODE_THREADS, 1, 1);
  run_op(&cmd, k_comb, (Buf[]){part, sink, gate, out_mul}, 4, &adp, sizeof adp,
         HEADS, m_rows, 1, COMBINE_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float m_f8_err = 0.0f;
  for (size_t i = 0; i < (size_t)m_rows * Q_DIM; i++)
    m_f8_err = fmaxf(m_f8_err, fabsf(((const float *)out_ref.ptr)[i] -
                                     ((const float *)out_mul.ptr)[i]));
  check_err("ink2_attend_part_fp8_rel_multi (window wrap)", m_f8_err, 0.005f);

  // 4. ink2_sconv_static_add (in-place ring update for rows = 8) &
  // ink2_loop_reset_copy.
  uint32_t sc_dim = 128, sc_rows = 8, sc_ring_rows = 19;
  Buf sc_x = gpu_alloc(gpu, slot, (size_t)sc_rows * sc_dim * sizeof(float));
  Buf sc_res = gpu_alloc(gpu, slot, (size_t)sc_rows * sc_dim * sizeof(float));
  Buf sc_out = gpu_alloc(gpu, slot, (size_t)sc_rows * sc_dim * sizeof(float));
  Buf sc_ring =
      gpu_alloc(gpu, slot, (size_t)sc_ring_rows * sc_dim * sizeof(float));
  Buf sc_w = gpu_alloc(gpu, slot, (size_t)sc_dim * SCONV_K * sizeof(float));
  memset(sc_ring.ptr, 0, sc_ring.size);
  for (size_t i = 0; i < (size_t)sc_rows * sc_dim; i++) {
    ((float *)sc_x.ptr)[i] = rng_f32(&rng);
    ((float *)sc_res.ptr)[i] = rng_f32(&rng);
  }
  for (size_t i = 0; i < (size_t)sc_dim * SCONV_K; i++)
    ((float *)sc_w.ptr)[i] = rng_f32(&rng) * 0.5f;
  SconvParam sp = {sc_rows, sc_dim, sc_ring_rows, 0, 1};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_sconv_add, (Buf[]){sc_x, sc_ring, sc_w, sc_res, sc_out}, 5,
         &sp, sizeof sp, (sc_dim + 63) / 64, sc_rows, 1, 64, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float sc_err = 0.0f;
  for (uint32_t r = 0; r < sc_rows; r++) {
    for (uint32_t c = 0; c < sc_dim; c++) {
      float sum = 0.0f;
      for (uint32_t lag = 0; lag < SCONV_K; lag++) {
        if (r < lag) continue;
        sum += ((const float *)sc_w.ptr)[c * SCONV_K + (SCONV_K - 1 - lag)] *
               ((const float *)sc_x.ptr)[(r - lag) * sc_dim + c];
      }
      float ref =
          bf_round(((const float *)sc_res.ptr)[r * sc_dim + c] +
                   bf_round((sum + ((const float *)sc_x.ptr)[r * sc_dim + c]) *
                            STATIC_SCONV_SCALE));
      sc_err = fmaxf(sc_err,
                     fabsf(((const float *)sc_out.ptr)[r * sc_dim + c] - ref));
      sc_err =
          fmaxf(sc_err, fabsf(((const float *)sc_ring.ptr)[r * sc_dim + c] -
                              ((const float *)sc_x.ptr)[r * sc_dim + c]));
    }
  }
  check_err("ink2_sconv_static_add (in-place ring)", sc_err, TOL_F32);

  uint32_t ncpy = sc_rows * sc_dim;
  Buf lc_a = gpu_alloc(gpu, slot, ncpy * sizeof(float));
  Buf lc_b = gpu_alloc(gpu, slot, ncpy * sizeof(float));
  Buf lc_c = gpu_alloc(gpu, slot, ncpy * sizeof(float));
  Buf lc_d = gpu_alloc(gpu, slot, ncpy * sizeof(float));
  Buf lc_e = gpu_alloc(gpu, slot, ncpy * sizeof(float));
  for (uint32_t i = 0; i < ncpy; i++) {
    ((float *)lc_a.ptr)[i] = (float)i + 1.0f;
    ((float *)lc_c.ptr)[i] = (float)i + 100.0f;
    ((float *)lc_e.ptr)[i] = (float)i + 200.0f;
  }
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_loop_copy, (Buf[]){lc_a, lc_b, lc_c, lc_d, lc_e}, 5, &ncpy,
         sizeof ncpy, (ncpy + 255) / 256, 1, 1, 256, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float lc_err = 0.0f;
  for (uint32_t i = 0; i < ncpy; i++) {
    lc_err =
        fmaxf(lc_err, fabsf(((const float *)lc_b.ptr)[i] - ((float)i + 1.0f)));
    lc_err = fmaxf(lc_err,
                   fabsf(((const float *)lc_d.ptr)[i] - ((float)i + 100.0f)));
    lc_err = fmaxf(lc_err,
                   fabsf(((const float *)lc_c.ptr)[i] - ((float)i + 200.0f)));
  }
  check_err("ink2_loop_reset_copy", lc_err, TOL_F32);

  Buf to_free[] = {
      w_qgrs,  w_k,   w_v,  x0,      x1,      yq,      yg,   yr,     ys,
      yk,      yv,    yd,   rids,    rw,      ptok,    pw,   tp,     mv_t,
      mm_t,    ind_b, q_hm, k_bf,    v_bf,    k_f8,    v_f8, r_out,  rel_t,
      sink,    gate,  part, out_ref, out_mul, dummy_t, sc_x, sc_res, sc_out,
      sc_ring, sc_w,  lc_a, lc_b,    lc_c,    lc_d,    lc_e};
  for (size_t i = 0; i < sizeof to_free / sizeof *to_free; i++)
    gpu_free(&to_free[i]);
}

// Parameter structs for Inkling-2-Mini prefill staging and 3-way message gates.
typedef struct {
  // First historical position, history row count, ring capacity.
  uint32_t hist_lo, hist_n, ring_rows;
} SlideStageParam;

typedef struct {
  // Active rows, Q/R head-major stride, chunk pos0, history rows, ring
  // capacity.
  uint32_t rows, q_stride, pos0, hist_n, ring_rows;
} SlidePrepParam;

typedef struct {
  // Active rows, hidden width, gate rank, h/m slice strides, distinct_h flag.
  uint32_t rows, dim, rank, h_stride_rows, m_stride_rows, distinct_h;
  // Unweighted RMSNorm epsilon.
  float eps;
} Msg3Param;

// Tests Inkling-2-Mini prefill kernels: linear sliding-window KV staging,
// GPU prefill MoE grouping, FP16 adaptive NVFP4 and native hardware MXFP8 MoE
// GEMMs, hardware matmul2d message gates, and 32x64 narrow MM.
static void test_prefill_overhaul_kernels(Gpu *gpu, MemorySlot *slot) {
  int k_stage = gpu_find_kernel(gpu, "ink2_slide_kv_stage");
  int k_stage_fp8 = gpu_find_kernel(gpu, "ink2_slide_kv_stage_fp8");
  int k_sprep = gpu_find_kernel(gpu, "ink2_qkvr_prep_slide_prefill");
  int k_sprep_fp8 = gpu_find_kernel(gpu, "ink2_qkvr_prep_fp8_slide_prefill");
  int k_pref = gpu_find_kernel(gpu, "ink2_attend_prefill_rel");
  int k_grp_pref = gpu_find_kernel(gpu, "ink2_moe_group_prefill");
  int k_gather_f16 = gpu_find_kernel(gpu, "ink2_moe_gather_f16");
  int k_nv_up_f16 = gpu_find_kernel(gpu, "ink2_moe_nvfp4_up_mm_f16");
  int k_nv_dn_f16 = gpu_find_kernel(gpu, "ink2_moe_nvfp4_down_mm_f16");
  int k_mx_up_f16 = gpu_find_kernel(gpu, "ink2_moe_mxfp8_up_mm_f16");
  int k_mx_dn_f16 = gpu_find_kernel(gpu, "ink2_moe_mxfp8_down_mm_f16");
  int k_mg = gpu_find_kernel(gpu, "ink2_msg_gate_apply");
  int k_mg_mm = gpu_find_kernel(gpu, "ink2_msg_gate_apply_mm");
  int k_mg3 = gpu_find_kernel(gpu, "ink2_msg_gate_apply_3");
  int k_mg3_mm = gpu_find_kernel(gpu, "ink2_msg_gate_apply_3_mm");
  int k_md3_mm = gpu_find_kernel(gpu, "ink2_msg_down_3_mm");
  int k_mm_bf16 = gpu_find_kernel(gpu, "mm_bf16");
  int k_mm_narrow = gpu_find_kernel(gpu, "ink2_mm_bf16_narrow");

  uint32_t rng = 0x77cc3399u;

  // 1. Sliding-window staging + prep across ring wrap-around (ring = 1040,
  // pos0 = 1024, rows = 128) for both BF16 and FP8 KV.
  uint32_t ring = WINDOW + 16u, pos0 = WINDOW, rows = 128u;
  uint32_t hist_lo = pos0 + 1u - WINDOW;
  uint32_t hist_n = pos0 - hist_lo;
  uint32_t slab_rows = hist_n + rows;
  uint32_t q_stride = ((rows + Q_PAD - 1u) / Q_PAD) * Q_PAD;
  uint32_t q_tiles = (rows + PREFILL_Q_GROUP - 1u) / PREFILL_Q_GROUP;

  Buf q_in = gpu_alloc(gpu, slot, (size_t)rows * Q_DIM * sizeof(float));
  Buf k_in = gpu_alloc(gpu, slot, (size_t)rows * KV_DIM * sizeof(float));
  Buf v_in = gpu_alloc(gpu, slot, (size_t)rows * KV_DIM * sizeof(float));
  Buf r_in = gpu_alloc(gpu, slot, (size_t)rows * HEADS * D_REL * sizeof(float));
  Buf q_sc = gpu_alloc(gpu, slot, (size_t)Q_DIM * sizeof(float));
  Buf r_sc = gpu_alloc(gpu, slot, (size_t)HEADS * D_REL * sizeof(float));
  Buf rel_t =
      gpu_alloc(gpu, slot, (size_t)REL_EXTENT * D_REL * sizeof(uint16_t));
  Buf sink = gpu_alloc(gpu, slot, (size_t)rows * HEADS * sizeof(float));
  Buf gate = gpu_alloc(gpu, slot, (size_t)rows * Q_DIM * sizeof(float));
  Buf q_hm = gpu_alloc(gpu, slot,
                       (size_t)HEADS * q_stride * HEAD_DIM * sizeof(uint16_t));
  Buf r_out =
      gpu_alloc(gpu, slot, (size_t)rows * HEADS * D_REL * sizeof(float));
  Buf k_ring = gpu_alloc(gpu, slot, (size_t)ring * KV_DIM * sizeof(uint16_t));
  Buf v_ring = gpu_alloc(gpu, slot, (size_t)ring * KV_DIM * sizeof(uint16_t));
  Buf k_ring_f8 = gpu_alloc(gpu, slot, (size_t)ring * FP8_KV_ROW_BYTES);
  Buf v_ring_f8 = gpu_alloc(gpu, slot, (size_t)ring * FP8_KV_ROW_BYTES);
  Buf k_slab =
      gpu_alloc(gpu, slot, (size_t)slab_rows * KV_DIM * sizeof(uint16_t));
  Buf v_slab =
      gpu_alloc(gpu, slot, (size_t)slab_rows * KV_DIM * sizeof(uint16_t));
  Buf k_slab_f8 =
      gpu_alloc(gpu, slot, (size_t)slab_rows * KV_DIM * sizeof(uint16_t));
  Buf v_slab_f8 =
      gpu_alloc(gpu, slot, (size_t)slab_rows * KV_DIM * sizeof(uint16_t));
  Buf out_ref = gpu_alloc(gpu, slot, (size_t)rows * Q_DIM * sizeof(float));

  for (size_t i = 0; i < (size_t)rows * Q_DIM; i++) {
    ((float *)q_in.ptr)[i] = rng_f32(&rng) * 2.0f;
    ((float *)gate.ptr)[i] = rng_f32(&rng);
  }
  for (size_t i = 0; i < (size_t)rows * KV_DIM; i++) {
    ((float *)k_in.ptr)[i] = rng_f32(&rng) * 2.0f;
    ((float *)v_in.ptr)[i] = rng_f32(&rng) * 2.0f;
  }
  for (size_t i = 0; i < (size_t)rows * HEADS * D_REL; i++)
    ((float *)r_in.ptr)[i] = rng_f32(&rng) * 1.5f;
  for (size_t i = 0; i < Q_DIM; i++)
    ((float *)q_sc.ptr)[i] = 0.5f + rng_f32(&rng) * 0.5f;
  for (size_t i = 0; i < HEADS * D_REL; i++)
    ((float *)r_sc.ptr)[i] = 0.5f + rng_f32(&rng) * 0.5f;
  for (size_t i = 0; i < (size_t)REL_EXTENT * D_REL; i++)
    ((uint16_t *)rel_t.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);
  for (size_t i = 0; i < (size_t)rows * HEADS; i++)
    ((float *)sink.ptr)[i] = rng_f32(&rng);

  uint16_t *hist_k_orig = xmalloc((size_t)ring * KV_DIM * sizeof(uint16_t));
  uint16_t *hist_v_orig = xmalloc((size_t)ring * KV_DIM * sizeof(uint16_t));
  for (uint32_t sl = 0; sl < ring; sl++) {
    int valid = (sl >= 1u && sl < WINDOW);
    for (uint32_t kh = 0; kh < KV_HEADS; kh++) {
      float kv[HEAD_DIM], vv[HEAD_DIM];
      for (uint32_t d = 0; d < HEAD_DIM; d++) {
        uint16_t kb = valid ? f32_to_bf16(rng_f32(&rng) * 0.6f) : 0x7FC0u;
        uint16_t vb = valid ? f32_to_bf16(rng_f32(&rng) * 0.6f) : 0x7FC0u;
        hist_k_orig[(size_t)sl * KV_DIM + kh * HEAD_DIM + d] = kb;
        hist_v_orig[(size_t)sl * KV_DIM + kh * HEAD_DIM + d] = vb;
        kv[d] = valid ? bf16_to_f32(kb) : 0.0f;
        vv[d] = valid ? bf16_to_f32(vb) : 0.0f;
      }
      fp8_kv_pack_head((uint8_t *)k_ring_f8.ptr, sl, kh, kv);
      fp8_kv_pack_head((uint8_t *)v_ring_f8.ptr, sl, kh, vv);
    }
  }
  memcpy(k_ring.ptr, hist_k_orig, (size_t)ring * KV_DIM * sizeof(uint16_t));
  memcpy(v_ring.ptr, hist_v_orig, (size_t)ring * KV_DIM * sizeof(uint16_t));

  SlideStageParam ssp = {hist_lo, hist_n, ring};
  SlidePrepParam spp = {rows, q_stride, pos0, hist_n, ring};
  AttendPrefillParam app = {rows, q_stride, hist_n, 0u, WINDOW, 0u, 0u, 0u};

  GpuCommandBuffer cmd = gpu_begin(gpu);
  run_op(&cmd, k_stage, (Buf[]){k_ring, v_ring, k_slab, v_slab}, 4, &ssp,
         sizeof ssp, hist_n, 1, 1, ROW_THREADS, 1, 1);
  run_op(&cmd, k_sprep,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, k_ring, v_ring,
                 k_slab, v_slab, r_out},
         12, &spp, sizeof spp, QKVR_HEADS, rows, 1, QKVR_THREADS, 1, 1);
  run_op(&cmd, k_pref,
         (Buf[]){q_hm, k_slab, v_slab, r_out, rel_t, sink, gate, out_ref}, 8,
         &app, sizeof app, q_tiles * HEADS, 1, 1, PREFILL_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);

  int stage_ok = 1;
  const uint16_t *ksl = (const uint16_t *)k_slab.ptr;
  const uint16_t *vsl = (const uint16_t *)v_slab.ptr;
  const uint16_t *krp = (const uint16_t *)k_ring.ptr;
  const uint16_t *vrp = (const uint16_t *)v_ring.ptr;
  for (uint32_t r = 0; r < hist_n && stage_ok; r++) {
    uint32_t sl = (hist_lo + r) % ring;
    if (memcmp(ksl + (size_t)r * KV_DIM, hist_k_orig + (size_t)sl * KV_DIM,
               KV_DIM * sizeof(uint16_t)) != 0 ||
        memcmp(vsl + (size_t)r * KV_DIM, hist_v_orig + (size_t)sl * KV_DIM,
               KV_DIM * sizeof(uint16_t)) != 0)
      stage_ok = 0;
  }
  for (uint32_t r = 0; r < rows && stage_ok; r++) {
    uint32_t sl = (pos0 + r) % ring;
    if (memcmp(ksl + (size_t)(hist_n + r) * KV_DIM, krp + (size_t)sl * KV_DIM,
               KV_DIM * sizeof(uint16_t)) != 0 ||
        memcmp(vsl + (size_t)(hist_n + r) * KV_DIM, vrp + (size_t)sl * KV_DIM,
               KV_DIM * sizeof(uint16_t)) != 0)
      stage_ok = 0;
  }
  for (size_t i = 0; i < (size_t)rows * Q_DIM && stage_ok; i++)
    if (!isfinite(((const float *)out_ref.ptr)[i])) stage_ok = 0;
  check(stage_ok, "ink2_slide_kv_stage + ink2_qkvr_prep_slide_prefill wrap");

  cmd = gpu_begin(gpu);
  run_op(&cmd, k_stage_fp8, (Buf[]){k_ring_f8, v_ring_f8, k_slab_f8, v_slab_f8},
         4, &ssp, sizeof ssp, hist_n, 1, 1, ROW_THREADS, 1, 1);
  run_op(&cmd, k_sprep_fp8,
         (Buf[]){q_in, k_in, v_in, r_in, q_sc, r_sc, q_hm, k_ring_f8, v_ring_f8,
                 k_slab_f8, v_slab_f8, r_out},
         12, &spp, sizeof spp, QKVR_HEADS, rows, 1, QKVR_THREADS, 1, 1);
  run_op(&cmd, k_pref,
         (Buf[]){q_hm, k_slab_f8, v_slab_f8, r_out, rel_t, sink, gate, out_ref},
         8, &app, sizeof app, q_tiles * HEADS, 1, 1, PREFILL_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  int f8_stage_ok = 1;
  for (size_t i = 0; i < (size_t)rows * Q_DIM && f8_stage_ok; i++)
    if (!isfinite(((const float *)out_ref.ptr)[i])) f8_stage_ok = 0;
  check(f8_stage_ok, "ink2_slide_kv_stage_fp8 + qkvr_prep_fp8_slide_prefill");

  // 2. ink2_moe_group_prefill on 134 rows (1072 pairs): expert 0 has 134 pairs
  // (64 + 64 in mm_tiles + 6 tail routed to mv_tiles), expert 1 has 70 pairs
  // (64 in mm_tiles + 6 in mv_tiles), expert 2 has 64 pairs.
  constexpr uint32_t MM_GROUP_MAX = 64u;
  uint32_t g_rows = 134u, g_pairs = g_rows * TOPK;
  Buf rids = gpu_alloc(gpu, slot, (size_t)g_pairs * sizeof(uint32_t));
  Buf rw = gpu_alloc(gpu, slot, (size_t)g_pairs * sizeof(float));
  Buf ptok = gpu_alloc(gpu, slot, (size_t)g_pairs * sizeof(int));
  Buf pw = gpu_alloc(gpu, slot, (size_t)g_pairs * sizeof(float));
  Buf tp = gpu_alloc(gpu, slot, (size_t)g_pairs * sizeof(int));
  Buf mv_t = gpu_alloc(gpu, slot, (size_t)EXPERTS * sizeof(MoeTile));
  Buf mm_t = gpu_alloc(gpu, slot,
                       (size_t)(EXPERTS + g_pairs / MM_GROUP_MAX + 1u) *
                           sizeof(MoeTile));
  Buf ind_b = gpu_alloc(gpu, slot, 15 * sizeof(uint32_t));
  uint32_t exp_cnt[EXPERTS] = {0};
  for (uint32_t r = 0; r < g_rows; r++) {
    ((uint32_t *)rids.ptr)[r * TOPK + 0] = 0u;  // count = 134 -> 2 mm + 1 mv(6)
    ((uint32_t *)rids.ptr)[r * TOPK + 1] = r < 70u ? 1u : 2u;  // 70 (64+6) & 64
    for (uint32_t k = 2; k < TOPK; k++)
      ((uint32_t *)rids.ptr)[r * TOPK + k] =
          3u + ((r * 7u + k * 13u) % (EXPERTS - 3u));
    for (uint32_t k = 0; k < TOPK; k++) {
      exp_cnt[((uint32_t *)rids.ptr)[r * TOPK + k]]++;
      ((float *)rw.ptr)[r * TOPK + k] = 0.05f + 0.01f * (float)k;
    }
  }

  struct {
    uint32_t rows, topk, gx13_mv, gx2_mv, gx13_mm, gx2_mm, gx_gather;
  } gip = {g_rows, TOPK, 128u, 72u, 64u, 36u, 18u};

  cmd = gpu_begin(gpu);
  run_op(&cmd, k_grp_pref, (Buf[]){rids, rw, ptok, pw, tp, mv_t, mm_t, ind_b},
         8, &gip, sizeof gip, 1, 1, 1, ROUTE_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  uint32_t want_mv = 0u, want_mm = 0u;
  for (uint32_t e = 0; e < EXPERTS; e++) {
    uint32_t full = exp_cnt[e] / MM_GROUP_MAX;
    uint32_t rem = exp_cnt[e] - full * MM_GROUP_MAX;
    if (rem > 0u && rem <= 8u) want_mv++;
    want_mm += full + (rem > 8u ? 1u : 0u);
  }
  const uint32_t *ip = (const uint32_t *)ind_b.ptr;
  int gp_ok = (ip[1] == want_mv && ip[4] == want_mv && ip[10] == want_mm &&
               ip[13] == want_mm && ip[7] == g_pairs);
  const int *ptp = (const int *)ptok.ptr;
  const float *pwp = (const float *)pw.ptr;
  const int *tpp = (const int *)tp.ptr;
  for (uint32_t p = 0; p < g_pairs && gp_ok; p++) {
    int pos = tpp[p];
    if (pos < 0 || (uint32_t)pos >= g_pairs || ptp[pos] != (int)(p / TOPK) ||
        fabsf(pwp[pos] - ((const float *)rw.ptr)[p]) > TOL_F32)
      gp_ok = 0;
  }
  uint32_t sum_pairs = 0u;
  for (uint32_t t = 0; t < want_mv && gp_ok; t++) {
    MoeTile tl = ((const MoeTile *)mv_t.ptr)[t];
    sum_pairs += tl.count;
    if (tl.count == 0u || tl.count > 8u) gp_ok = 0;
  }
  for (uint32_t t = 0; t < want_mm && gp_ok; t++) {
    MoeTile tl = ((const MoeTile *)mm_t.ptr)[t];
    sum_pairs += tl.count;
    if (tl.count <= 8u || tl.count > MM_GROUP_MAX) gp_ok = 0;
  }
  if (sum_pairs != g_pairs) gp_ok = 0;
  check(gp_ok, "ink2_moe_group_prefill partitions 64-pair mm + <=8 tail mv");

  // 3. Adaptive 32/64-row FP16 NVFP4 and native hardware MXFP8 MoE GEMMs
  // (3 tiles with counts 20 <= 32, 32 <= 32, and 56 <= 64 -> 108 pairs total).
  uint32_t f_dim = 256u, f_inter = 128u, f_n13 = 2u * f_inter, f_nexp = 3u;
  uint32_t f_counts[3] = {20u, 32u, 56u};
  uint32_t f_pairs = f_counts[0] + f_counts[1] + f_counts[2];
  Buf fx = gpu_alloc(gpu, slot, (size_t)f_pairs * f_dim * sizeof(float));
  Buf fx_f16 = gpu_alloc(
      gpu, slot, (size_t)(f_pairs + MM_GROUP_MAX) * f_dim * sizeof(uint16_t));
  Buf fh_f16 = gpu_alloc(
      gpu, slot, (size_t)(f_pairs + MM_GROUP_MAX) * f_inter * sizeof(uint16_t));
  Buf fy_pair = gpu_alloc(gpu, slot, (size_t)f_pairs * f_dim * sizeof(float));
  Buf f_ptok = gpu_alloc(gpu, slot, (size_t)f_pairs * sizeof(int));
  Buf f_pw = gpu_alloc(gpu, slot, (size_t)f_pairs * sizeof(float));
  Buf f_tiles = gpu_alloc(gpu, slot, f_nexp * sizeof(MoeTile));
  memset(fx_f16.ptr, 0, fx_f16.size);
  memset(fh_f16.ptr, 0, fh_f16.size);
  for (uint32_t i = 0; i < f_pairs * f_dim; i++)
    ((float *)fx.ptr)[i] = bf_round(rng_f32(&rng) * 0.5f);
  for (uint32_t i = 0; i < f_pairs; i++) {
    ((int *)f_ptok.ptr)[i] = (int)i;
    ((float *)f_pw.ptr)[i] = 0.4f + rng_f32(&rng) * 0.3f;
  }
  uint32_t f_off = 0u;
  for (uint32_t e = 0; e < f_nexp; e++) {
    ((MoeTile *)f_tiles.ptr)[e] = (MoeTile){e, f_off, f_counts[e], 0u};
    f_off += f_counts[e];
  }

  // 3a. NVFP4 FP16 adaptive GEMM (includes subnormal FP8 scale bytes
  // 0x01..0x07).
  Buf fnv_w13 = gpu_alloc(gpu, slot, (size_t)f_nexp * f_n13 * (f_dim / 2));
  Buf fnv_s13 =
      gpu_alloc(gpu, slot, (size_t)f_nexp * f_n13 * (f_dim / NVFP4_BLOCK));
  Buf fnv_f13 = gpu_alloc(gpu, slot, (size_t)f_nexp * sizeof(float));
  Buf fnv_w2 = gpu_alloc(gpu, slot, (size_t)f_nexp * f_dim * (f_inter / 2));
  Buf fnv_s2 =
      gpu_alloc(gpu, slot, (size_t)f_nexp * f_dim * (f_inter / NVFP4_BLOCK));
  Buf fnv_f2 = gpu_alloc(gpu, slot, (size_t)f_nexp * sizeof(float));
  Buf fnv_refs = gpu_alloc(gpu, slot, (size_t)f_nexp * sizeof(ExpertRef));
  for (size_t i = 0; i < fnv_w13.size; i++)
    ((uint8_t *)fnv_w13.ptr)[i] = (uint8_t)rng_next(&rng);
  for (size_t i = 0; i < fnv_s13.size; i++)
    ((uint8_t *)fnv_s13.ptr)[i] =
        (i & 15u) == 0u ? (uint8_t)(1u + (rng_next(&rng) % 7u))
                        : (uint8_t)(0x24u + (rng_next(&rng) % 0x14u));
  for (size_t i = 0; i < fnv_w2.size; i++)
    ((uint8_t *)fnv_w2.ptr)[i] = (uint8_t)rng_next(&rng);
  for (size_t i = 0; i < fnv_s2.size; i++)
    ((uint8_t *)fnv_s2.ptr)[i] =
        (i & 15u) == 0u ? (uint8_t)(1u + (rng_next(&rng) % 7u))
                        : (uint8_t)(0x24u + (rng_next(&rng) % 0x14u));
  for (uint32_t e = 0; e < f_nexp; e++) {
    ((float *)fnv_f13.ptr)[e] = 0.13f + 0.03f * (float)e;
    ((float *)fnv_f2.ptr)[e] = 0.11f + 0.04f * (float)e;
    ((ExpertRef *)fnv_refs.ptr)[e] = (ExpertRef){
        .w13 =
            fnv_w13.address + fnv_w13.off + (uint64_t)e * f_n13 * (f_dim / 2),
        .s13 = fnv_s13.address + fnv_s13.off +
               (uint64_t)e * f_n13 * (f_dim / NVFP4_BLOCK),
        .w2 = fnv_w2.address + fnv_w2.off + (uint64_t)e * f_dim * (f_inter / 2),
        .s2 = fnv_s2.address + fnv_s2.off +
              (uint64_t)e * f_dim * (f_inter / NVFP4_BLOCK)};
  }
  uint32_t f_dim4 = f_dim / VEC4_WIDTH;
  MoeParam fmp13 = {f_n13, f_dim, f_pairs, f_nexp, GATE_CAP, UP_CAP};
  MoeParam fmp2 = {f_dim, f_inter, f_pairs, f_nexp, GATE_CAP, UP_CAP};
  cmd = gpu_begin(gpu);
  gpu_declare_read(&cmd, &fnv_w13);
  gpu_declare_read(&cmd, &fnv_s13);
  gpu_declare_read(&cmd, &fnv_w2);
  gpu_declare_read(&cmd, &fnv_s2);
  run_op(&cmd, k_gather_f16, (Buf[]){fx, f_ptok, fx_f16}, 3, &f_dim4,
         sizeof f_dim4, (f_dim4 + 31u) / 32u, f_pairs, 1, 32, 1, 1);
  run_op(&cmd, k_nv_up_f16, (Buf[]){fnv_refs, fnv_f13, fx_f16, f_tiles, fh_f16},
         5, &fmp13, sizeof fmp13, f_n13 / MM_TILE, f_nexp, 1, MM_THREADS, 1, 1);
  run_op(&cmd, k_nv_dn_f16,
         (Buf[]){fnv_refs, fnv_f2, fh_f16, f_pw, f_tiles, fy_pair}, 6, &fmp2,
         sizeof fmp2, f_dim / MM_TILE, f_nexp, 1, MM_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float nv_f16_err = 0.0f;
  const uint8_t *fnw13 = fnv_w13.ptr, *fns13 = fnv_s13.ptr, *fnw2 = fnv_w2.ptr,
                *fns2 = fnv_s2.ptr;
  for (uint32_t ti = 0; ti < f_nexp; ti++) {
    MoeTile tl = ((const MoeTile *)f_tiles.ptr)[ti];
    for (uint32_t r = 0; r < tl.count; r++) {
      uint32_t pr = tl.start + r;
      float href[128];
      for (uint32_t j = 0; j < f_inter; j++) {
        double ag = 0.0, au = 0.0;
        for (uint32_t c = 0; c < f_dim; c++) {
          uint8_t bg = fnw13[(tl.expert * f_n13 + 2 * j) * (f_dim / 2) + c / 2];
          uint8_t bu =
              fnw13[(tl.expert * f_n13 + 2 * j + 1) * (f_dim / 2) + c / 2];
          float vg =
              E2M1_TABLE[(c & 1) ? (bg >> E2M1_SHIFT) : (bg & E2M1_MASK)];
          float vu =
              E2M1_TABLE[(c & 1) ? (bu >> E2M1_SHIFT) : (bu & E2M1_MASK)];
          float sg = e4m3_to_f32(
              fns13[(tl.expert * f_n13 + 2 * j) * (f_dim / NVFP4_BLOCK) +
                    c / NVFP4_BLOCK]);
          float su = e4m3_to_f32(
              fns13[(tl.expert * f_n13 + 2 * j + 1) * (f_dim / NVFP4_BLOCK) +
                    c / NVFP4_BLOCK]);
          float xv = ((const float *)fx.ptr)[pr * f_dim + c];
          ag +=
              (double)(vg * sg * ((const float *)fnv_f13.ptr)[tl.expert]) * xv;
          au +=
              (double)(vu * su * ((const float *)fnv_f13.ptr)[tl.expert]) * xv;
        }
        href[j] =
            cpu_softcapped_swiglu(bf_round((float)ag), bf_round((float)au));
      }
      for (uint32_t d = 0; d < f_dim; d++) {
        double acc = 0.0;
        for (uint32_t j = 0; j < f_inter; j++) {
          uint8_t b = fnw2[(tl.expert * f_dim + d) * (f_inter / 2) + j / 2];
          float v = E2M1_TABLE[(j & 1) ? (b >> E2M1_SHIFT) : (b & E2M1_MASK)];
          float s = e4m3_to_f32(
              fns2[(tl.expert * f_dim + d) * (f_inter / NVFP4_BLOCK) +
                   j / NVFP4_BLOCK]);
          acc += (double)(v * s * ((const float *)fnv_f2.ptr)[tl.expert]) *
                 href[j];
        }
        float ref = bf_round((float)acc) * ((const float *)f_pw.ptr)[pr];
        nv_f16_err =
            fmaxf(nv_f16_err,
                  fabsf(((const float *)fy_pair.ptr)[pr * f_dim + d] - ref));
      }
    }
  }
  check_err("ink2_moe_nvfp4_mm_f16 (32/64/128 tiles)", nv_f16_err, TOL_BF16);

  // 3b. Native hardware half x MXFP8 GEMM (32/64/128 tiles).
  Buf fmx_w13 = gpu_alloc(gpu, slot, (size_t)f_nexp * f_n13 * f_dim);
  Buf fmx_s13 =
      gpu_alloc(gpu, slot, (size_t)f_nexp * f_n13 * (f_dim / MXFP8_BLOCK));
  Buf fmx_w2 = gpu_alloc(gpu, slot, (size_t)f_nexp * f_dim * f_inter);
  Buf fmx_s2 =
      gpu_alloc(gpu, slot, (size_t)f_nexp * f_dim * (f_inter / MXFP8_BLOCK));
  Buf fmx_refs = gpu_alloc(gpu, slot, (size_t)f_nexp * sizeof(ExpertRef));
  for (size_t i = 0; i < fmx_w13.size; i++) {
    uint8_t c = (uint8_t)rng_next(&rng);
    if ((c & 0x7Fu) == 0x7Fu) c &= 0xFEu;
    ((uint8_t *)fmx_w13.ptr)[i] = c;
  }
  for (size_t i = 0; i < fmx_s13.size; i++)
    ((uint8_t *)fmx_s13.ptr)[i] = (uint8_t)(119u + (rng_next(&rng) % 4u));
  for (size_t i = 0; i < fmx_w2.size; i++) {
    uint8_t c = (uint8_t)rng_next(&rng);
    if ((c & 0x7Fu) == 0x7Fu) c &= 0xFEu;
    ((uint8_t *)fmx_w2.ptr)[i] = c;
  }
  for (size_t i = 0; i < fmx_s2.size; i++)
    ((uint8_t *)fmx_s2.ptr)[i] = (uint8_t)(119u + (rng_next(&rng) % 4u));
  for (uint32_t e = 0; e < f_nexp; e++) {
    ((ExpertRef *)fmx_refs.ptr)[e] = (ExpertRef){
        .w13 = fmx_w13.address + fmx_w13.off + (uint64_t)e * f_n13 * f_dim,
        .s13 = fmx_s13.address + fmx_s13.off +
               (uint64_t)e * f_n13 * (f_dim / MXFP8_BLOCK),
        .w2 = fmx_w2.address + fmx_w2.off + (uint64_t)e * f_dim * f_inter,
        .s2 = fmx_s2.address + fmx_s2.off +
              (uint64_t)e * f_dim * (f_inter / MXFP8_BLOCK)};
  }
  cmd = gpu_begin(gpu);
  gpu_declare_read(&cmd, &fmx_w13);
  gpu_declare_read(&cmd, &fmx_s13);
  gpu_declare_read(&cmd, &fmx_w2);
  gpu_declare_read(&cmd, &fmx_s2);
  run_op(&cmd, k_mx_up_f16, (Buf[]){fmx_refs, fx_f16, f_tiles, fh_f16}, 4,
         &fmp13, sizeof fmp13, f_n13 / MM_TILE, f_nexp, 1, MM_THREADS, 1, 1);
  run_op(&cmd, k_mx_dn_f16, (Buf[]){fmx_refs, fh_f16, f_pw, f_tiles, fy_pair},
         5, &fmp2, sizeof fmp2, f_dim / MM_TILE, f_nexp, 1, MM_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float mx_f16_err = 0.0f;
  const uint8_t *fmw13 = fmx_w13.ptr, *fms13 = fmx_s13.ptr, *fmw2 = fmx_w2.ptr,
                *fms2 = fmx_s2.ptr;
  for (uint32_t ti = 0; ti < f_nexp; ti++) {
    MoeTile tl = ((const MoeTile *)f_tiles.ptr)[ti];
    for (uint32_t r = 0; r < tl.count; r++) {
      uint32_t pr = tl.start + r;
      float href[128];
      for (uint32_t j = 0; j < f_inter; j++) {
        double ag = 0.0, au = 0.0;
        for (uint32_t c = 0; c < f_dim; c++) {
          float vg =
              e4m3_to_f32(fmw13[(tl.expert * f_n13 + 2 * j) * f_dim + c]);
          float vu =
              e4m3_to_f32(fmw13[(tl.expert * f_n13 + 2 * j + 1) * f_dim + c]);
          float sg = ldexpf(
              1.0f,
              (int)fms13[(tl.expert * f_n13 + 2 * j) * (f_dim / MXFP8_BLOCK) +
                         c / MXFP8_BLOCK] -
                  (int)FP8_EXP_BIAS);
          float su = ldexpf(1.0f, (int)fms13[(tl.expert * f_n13 + 2 * j + 1) *
                                                 (f_dim / MXFP8_BLOCK) +
                                             c / MXFP8_BLOCK] -
                                      (int)FP8_EXP_BIAS);
          float xv = ((const float *)fx.ptr)[pr * f_dim + c];
          ag += (double)(vg * sg) * xv;
          au += (double)(vu * su) * xv;
        }
        href[j] =
            cpu_softcapped_swiglu(bf_round((float)ag), bf_round((float)au));
      }
      for (uint32_t d = 0; d < f_dim; d++) {
        double acc = 0.0;
        for (uint32_t j = 0; j < f_inter; j++) {
          float v = e4m3_to_f32(fmw2[(tl.expert * f_dim + d) * f_inter + j]);
          float s = ldexpf(
              1.0f,
              (int)fms2[(tl.expert * f_dim + d) * (f_inter / MXFP8_BLOCK) +
                        j / MXFP8_BLOCK] -
                  (int)FP8_EXP_BIAS);
          acc += (double)(v * s) * href[j];
        }
        float ref = bf_round((float)acc) * ((const float *)f_pw.ptr)[pr];
        float diff = fabsf(((const float *)fy_pair.ptr)[pr * f_dim + d] - ref);
        float denom = fmaxf(1.0f, fabsf(ref));
        mx_f16_err = fmaxf(mx_f16_err, diff / denom);
      }
    }
  }
  check_err("ink2_moe_mxfp8_mm_f16 native rel (32/64 tiles)", mx_f16_err,
            0.015f);

  // 4. Hardware matmul2d message gates (1-way and 3-way) + ink2_msg_down_3_mm
  // + ink2_mm_bf16_narrow (odd rows = 73 to test edge tiles).
  uint32_t m_rows = 73u, dim = 2304u, rank = 64u, cat_k = 2u * dim,
           narrow_n = 128u;
  Buf mh = gpu_alloc(gpu, slot, (size_t)3 * m_rows * dim * sizeof(float));
  Buf mm = gpu_alloc(gpu, slot, (size_t)3 * m_rows * dim * sizeof(float));
  Buf mg = gpu_alloc(gpu, slot, (size_t)3 * m_rows * rank * sizeof(float));
  Buf fw0 = gpu_alloc(gpu, slot, (size_t)dim * rank * sizeof(uint16_t));
  Buf gw0 = gpu_alloc(gpu, slot, (size_t)dim * rank * sizeof(uint16_t));
  Buf fw1 = gpu_alloc(gpu, slot, (size_t)dim * rank * sizeof(uint16_t));
  Buf gw1 = gpu_alloc(gpu, slot, (size_t)dim * rank * sizeof(uint16_t));
  Buf fw2 = gpu_alloc(gpu, slot, (size_t)dim * rank * sizeof(uint16_t));
  Buf gw2 = gpu_alloc(gpu, slot, (size_t)dim * rank * sizeof(uint16_t));
  Buf mg_out_ref =
      gpu_alloc(gpu, slot, (size_t)3 * m_rows * dim * sizeof(float));
  Buf mg_out_mm =
      gpu_alloc(gpu, slot, (size_t)3 * m_rows * dim * sizeof(float));
  for (size_t i = 0; i < (size_t)3 * m_rows * dim; i++) {
    ((float *)mh.ptr)[i] = rng_f32(&rng);
    ((float *)mm.ptr)[i] = rng_f32(&rng);
  }
  for (size_t i = 0; i < (size_t)3 * m_rows * rank; i++)
    ((float *)mg.ptr)[i] = bf_round(rng_f32(&rng) * 0.5f);
  Buf wlist[] = {fw0, gw0, fw1, gw1, fw2, gw2};
  for (int wi = 0; wi < 6; wi++)
    for (size_t i = 0; i < (size_t)dim * rank; i++)
      ((uint16_t *)wlist[wi].ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.3f);

  MsgGateParam mgp = {m_rows, dim, rank, RMS_EPS};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_mg, (Buf[]){mh, mm, mg, fw0, gw0, mg_out_ref}, 6, &mgp,
         sizeof mgp, (dim + MV_ROWS_PER_TG - 1u) / MV_ROWS_PER_TG,
         (m_rows + 7u) / 8u, 1, ROW_THREADS, 1, 1);
  run_op(&cmd, k_mg_mm, (Buf[]){mh, mm, mg, fw0, gw0, mg_out_mm}, 6, &mgp,
         sizeof mgp, (dim + MM_TILE - 1u) / MM_TILE,
         (m_rows + MM_TILE - 1u) / MM_TILE, 1, MM_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float mg_err = 0.0f;
  for (size_t i = 0; i < (size_t)m_rows * dim; i++)
    mg_err = fmaxf(mg_err, fabsf(((const float *)mg_out_ref.ptr)[i] -
                                 ((const float *)mg_out_mm.ptr)[i]));
  check_err("ink2_msg_gate_apply_mm vs scalar", mg_err, 5e-3f);

  Msg3Param m3p = {m_rows, dim, rank, m_rows, m_rows, 1u, RMS_EPS};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_mg3,
         (Buf[]){mh, mm, mg, fw0, gw0, fw1, gw1, fw2, gw2, mg_out_ref}, 10,
         &m3p, sizeof m3p, (dim + MV_ROWS_PER_TG - 1u) / MV_ROWS_PER_TG,
         (m_rows + 7u) / 8u, 3, ROW_THREADS, 1, 1);
  run_op(&cmd, k_mg3_mm,
         (Buf[]){mh, mm, mg, fw0, gw0, fw1, gw1, fw2, gw2, mg_out_mm}, 10, &m3p,
         sizeof m3p, (dim + MM_TILE - 1u) / MM_TILE,
         (m_rows + MM_TILE - 1u) / MM_TILE, 3, MM_THREADS, 1, 1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float mg3_err = 0.0f;
  for (size_t i = 0; i < (size_t)3 * m_rows * dim; i++)
    mg3_err = fmaxf(mg3_err, fabsf(((const float *)mg_out_ref.ptr)[i] -
                                   ((const float *)mg_out_mm.ptr)[i]));
  check_err("ink2_msg_gate_apply_3_mm vs scalar", mg3_err, 5e-3f);

  // 5. ink2_msg_down_3_mm and ink2_mm_bf16_narrow vs mm_bf16.
  Buf dw0 = gpu_alloc(gpu, slot, (size_t)rank * cat_k * sizeof(uint16_t));
  Buf dw1 = gpu_alloc(gpu, slot, (size_t)rank * cat_k * sizeof(uint16_t));
  Buf dw2 = gpu_alloc(gpu, slot, (size_t)rank * cat_k * sizeof(uint16_t));
  Buf dcat = gpu_alloc(gpu, slot, (size_t)3 * m_rows * cat_k * sizeof(float));
  Buf dout_ref =
      gpu_alloc(gpu, slot, (size_t)3 * m_rows * rank * sizeof(float));
  Buf dout_mm = gpu_alloc(gpu, slot, (size_t)3 * m_rows * rank * sizeof(float));
  Buf nw = gpu_alloc(gpu, slot, (size_t)narrow_n * dim * sizeof(uint16_t));
  Buf nout_ref =
      gpu_alloc(gpu, slot, (size_t)m_rows * narrow_n * sizeof(float));
  Buf nout_mm = gpu_alloc(gpu, slot, (size_t)m_rows * narrow_n * sizeof(float));
  for (size_t i = 0; i < (size_t)rank * cat_k; i++) {
    ((uint16_t *)dw0.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);
    ((uint16_t *)dw1.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);
    ((uint16_t *)dw2.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);
  }
  for (size_t i = 0; i < (size_t)3 * m_rows * cat_k; i++)
    ((float *)dcat.ptr)[i] = bf_round(rng_f32(&rng) * 0.3f);
  for (size_t i = 0; i < (size_t)narrow_n * dim; i++)
    ((uint16_t *)nw.ptr)[i] = f32_to_bf16(rng_f32(&rng) * 0.2f);

  uint32_t dmk[2] = {m_rows, cat_k};

  struct {
    uint32_t m, n, k, round, lda, ldy;
  } dmp = {m_rows, rank, cat_k, 1u, cat_k, rank},
    nmp = {m_rows, narrow_n, dim, 0u, dim, narrow_n};

  Buf dws[3] = {dw0, dw1, dw2};
  cmd = gpu_begin(gpu);
  run_op(&cmd, k_md3_mm, (Buf[]){dw0, dw1, dw2, dcat, dout_mm}, 5, dmk,
         sizeof dmk, (m_rows + 31u) / 32u, 3, 1, MM_THREADS, 1, 1);
  for (int s = 0; s < 3; s++) {
    gpu_select_kernel(&cmd, k_mm_bf16);
    gpu_bind_buffer(&cmd, 0, &dws[s], 0);
    gpu_bind_buffer(&cmd, 2, &dcat, (size_t)s * m_rows * cat_k * sizeof(float));
    gpu_bind_buffer(&cmd, 3, &dout_ref,
                    (size_t)s * m_rows * rank * sizeof(float));
    gpu_copy_bytes(&cmd, 4, &dmp, sizeof dmp);
    gpu_run_kernel(&cmd, ((m_rows + 63u) / 64u) * ((rank + 63u) / 64u), 1, 1,
                   MM_THREADS, 1, 1);
  }
  gpu_select_kernel(&cmd, k_mm_bf16);
  gpu_bind_buffer(&cmd, 0, &nw, 0);
  gpu_bind_buffer(&cmd, 2, &mh, 0);
  gpu_bind_buffer(&cmd, 3, &nout_ref, 0);
  gpu_copy_bytes(&cmd, 4, &nmp, sizeof nmp);
  gpu_run_kernel(&cmd, ((m_rows + 63u) / 64u) * ((narrow_n + 63u) / 64u), 1, 1,
                 MM_THREADS, 1, 1);
  run_op(&cmd, k_mm_narrow, (Buf[]){nw, mh, nout_mm}, 3, &nmp, sizeof nmp,
         ((m_rows + 31u) / 32u) * ((narrow_n + 63u) / 64u), 1, 1, MM_THREADS, 1,
         1);
  gpu_commit(&cmd);
  gpu_sync(gpu);
  float md3_err = 0.0f, nar_err = 0.0f;
  for (size_t i = 0; i < (size_t)3 * m_rows * rank; i++)
    md3_err = fmaxf(md3_err, fabsf(((const float *)dout_ref.ptr)[i] -
                                   ((const float *)dout_mm.ptr)[i]));
  for (size_t i = 0; i < (size_t)m_rows * narrow_n; i++)
    nar_err = fmaxf(nar_err, fabsf(((const float *)nout_ref.ptr)[i] -
                                   ((const float *)nout_mm.ptr)[i]));
  check_err("ink2_msg_down_3_mm vs mm_bf16", md3_err, TOL_BF16);
  check_err("ink2_mm_bf16_narrow vs mm_bf16", nar_err, TOL_F32);

  free(hist_k_orig);
  free(hist_v_orig);
  Buf to_free[] = {
      q_in,       k_in,      v_in,     r_in,      q_sc,      r_sc,    rel_t,
      sink,       gate,      q_hm,     r_out,     k_ring,    v_ring,  k_ring_f8,
      v_ring_f8,  k_slab,    v_slab,   k_slab_f8, v_slab_f8, out_ref, rids,
      rw,         ptok,      pw,       tp,        mv_t,      mm_t,    ind_b,
      fx,         fx_f16,    fh_f16,   fy_pair,   f_ptok,    f_pw,    f_tiles,
      fnv_w13,    fnv_s13,   fnv_f13,  fnv_w2,    fnv_s2,    fnv_f2,  fnv_refs,
      fmx_w13,    fmx_s13,   fmx_w2,   fmx_s2,    fmx_refs,  mh,      mm,
      mg,         fw0,       gw0,      fw1,       gw1,       fw2,     gw2,
      mg_out_ref, mg_out_mm, dw0,      dw1,       dw2,       dcat,    dout_ref,
      dout_mm,    nw,        nout_ref, nout_mm};
  for (size_t i = 0; i < sizeof to_free / sizeof *to_free; i++)
    gpu_free(&to_free[i]);
}

int main(void) {
  Memory *memory = memory_new();
  MemorySlot *slot = memory_shared(memory);

  size_t len = 0;
  const char *src = kernel_library_source(&len);
  Gpu *gpu = gpu_new(src, len);

  test_embed_norm_and_softcap(gpu, slot);
  test_attn_res_and_msg_gate(gpu, slot);
  test_short_convs(gpu, slot);
  test_attention(gpu, slot);
  test_attention_fp8(gpu, slot);
  test_paged_global_kv(gpu, slot);
  test_router_and_moe(gpu, slot);
  test_copy_and_moe_group(gpu, slot);
  test_mm_bf16(gpu, slot);
  test_decode_verify_kernels(gpu, slot);
  test_prefill_overhaul_kernels(gpu, slot);

  gpu_return_freed_memory(gpu);
  return failures != 0;
}
