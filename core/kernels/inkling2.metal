// ---- Inkling-2-Mini: looped MoE language backbone ----
//
// Kernels for thinkingmachines/Inkling-2-Mini (model_type inkling2_loop).
// Constants match config.json and Hugging Face transformers modeling_inkling2.py
// / modular_inkling2_loop.py (PR 51050) / core_model_loading.py.

// Attention and model geometry (config.json text_config).
constant constexpr uint INK2_HEADS = 24, INK2_KV_HEADS = 8,
                        INK2_GQA = INK2_HEADS / INK2_KV_HEADS,
                        INK2_HEAD_DIM = 128, INK2_Q_DIM = INK2_HEADS * INK2_HEAD_DIM,
                        INK2_KV_DIM = INK2_KV_HEADS * INK2_HEAD_DIM,
                        INK2_D_REL = 16, INK2_REL_EXTENT = 1024,
                        INK2_WINDOW = 1024, INK2_SCONV_K = 4,
                        INK2_SCONV_RING = 19,  // 3 history + 16 rewind margin (model.h)
                        INK2_EXPERTS = 128, INK2_TOPK = 8,
                        INK2_INTER = 1152, INK2_DIM = 2304;
// Block sizes of quantized expert weights (hf_quant_config.json).
constant constexpr uint INK2_NVFP4_BLOCK = 16, INK2_MXFP8_BLOCK = 32;
// Packed FP8 E4M3 KV row geometry: 1,024 codes followed by 8 half per-head
// scales (scaled by 256 to cancel fp8x4's 2^-8), 16-byte aligned.
constant constexpr uint INK2_FP8_KV_SCALES_OFF = INK2_KV_DIM,
                        INK2_FP8_KV_ROW_BYTES = INK2_KV_DIM + INK2_KV_HEADS * 2u,
                        INK2_FP8_SIGN_SHIFT = 24u,
                        INK2_FP8_SIGN_MASK = 0x80u,
                        INK2_FP8_MAX_CODE = 0x7Eu,
                        INK2_FP8_EXP_BIAS = 7u,
                        INK2_FP8_MANT_BITS = 3u,
                        INK2_FP8_MANT_BASE = 8u,
                        INK2_F32_EXP_SHIFT = 23u,
                        INK2_F32_EXP_MASK = 0xFFu,
                        INK2_F32_EXP_BIAS = 127u;
// Maximum queries in AttnRes and simdgroups in 256-thread row kernels.
constant constexpr uint INK2_MAX_RES_BLOCKS = 5, INK2_MAX_RES_QUERIES = 4,
                        INK2_ROW_SGS = 8, INK2_ROW_MAX_V4 = 3;
// Bit-exact combined factor (2^14 * 2^8) folded out of NVFP4 inner loops.
constant constexpr float INK2_NVFP4_UNSCALE = 4194304.0f;  // 16384.0f * 256.0f
// Hardware SIMD width and tile sizes for Metal matrix kernels.
constant constexpr uint INK2_SIMD = 32, INK2_MM_TILE = 64, INK2_MM_SIMDGROUPS = 4,
                        INK2_DECODE_SGS = 4, INK2_DECODE_VEC4 = 4,
                        INK2_MV_ROWS = 4, INK2_MV_MAX_M = 8,
                        INK2_MV_SGS = 8, INK2_MAX_GATE_RANK = 128,
                        INK2_STAGE_HALF_K = 32, INK2_STAGE_VEC4S = 8,
                        INK2_ROUTE_SGS = INK2_EXPERTS / INK2_SIMD;
// Normalization, clipping, softcapping and scaling constants (config.json).
constant constexpr float INK2_RMS_EPS = 1e-6f, INK2_CLIP_EPS = 1e-6f,
                         INK2_QK_CLIP = 22.627416997969522f,
                         INK2_REL_CLIP = 8.0f, INK2_LOG_FLOOR = 8192.0f,
                         INK2_LOG_ALPHA = 0.1f, INK2_GATE_CAP = 4.0f,
                         INK2_UP_CAP = 25.0f, INK2_ROUTE_SCALE = 8.0f,
                         INK2_ROUTE_EPS = 1e-20f, INK2_LOGIT_CAP = 30.0f,
                         INK2_SCONV_STATIC_SCALE = 0.44721359549995793f,   // 1 / sqrt(4 + 1)
                         INK2_SCONV_DYNAMIC_SCALE = 0.33333333333333331f,  // 1 / sqrt(2 * 4 + 1)
                         INK2_FP8_SCALE = 256.0f,                          // cancels fp8x4's 2^-8
                         INK2_FP8_MAX_VAL = 448.0f,                        // largest finite E4M3 magnitude
                         INK2_FP8_MIN_NORMAL = 0.015625f,                  // 2^-6 smallest normal E4M3
                         INK2_FP8_SUBNORMAL_INV = 512.0f,                  // 2^9 subnormal quantum reciprocal
                         INK2_FP8_SCALE_RATIO = 256.0f / 448.0f,           // (1 / 448) * 256
                         INK2_HALF_MIN_NORMAL = 6.103515625e-5f,           // 2^-14 smallest normal FP16
                         INK2_HALF_MAX_VAL = 65504.0f;                     // largest finite FP16 magnitude

// Parameters for weighted RMSNorm and embedding lookup + norm.
struct Ink2NormParam {
  // Row width in floats and whether to round outputs to BF16.
  uint dim, round;
  // RMSNorm epsilon.
  float eps;
};

// Parameters for Block Attention Residuals (1, 3 or 4 queries).
struct Ink2AttnResParam {
  // Active token count, row stride between stacked blocks, hidden width.
  uint rows, block_stride, dim;
  // Number of completed blocks in `blocks` (1..4) and number of queries (1..4).
  uint nblocks, nqueries;
  // Row stride between query outputs (in rows, not floats).
  uint out_row_stride;
  // Unweighted RMSNorm epsilon.
  float eps;
};

// Parameters for loop message gate input concatenation and fused application.
struct Ink2MsgGateParam {
  // Active token count, hidden width, and bottleneck gate rank (64).
  uint rows, dim, rank;
  // Unweighted RMSNorm epsilon.
  float eps;
};

// Parameters for static and dynamic short causal convolutions (K = 4).
struct Ink2SconvParam {
  // Active token count, channel width, ring capacity in rows.
  uint rows, dim, ring_rows;
  // Position of row 0 when contiguous; ignored when per-row metadata is used.
  uint pos0;
  // Nonzero to round output to BF16.
  uint round;
};

// Per-row ring destination for batched multi-state short convolutions.
struct Ink2SconvTarget {
  // Device address of this state's FP32 ring buffer ([ring_rows, dim]).
  device float *ring;
  // Token position of this row.
  uint pos;
  // Padding for 16-byte alignment.
  uint pad;
};

// Per-row KV cache destination for batched multi-state attention and prep.
struct Ink2KvTarget {
  // Device addresses of this state's BF16 K and V buffers.
  device bfloat *k;
  device bfloat *v;
  // Token position of this row.
  uint pos;
  // Ring capacity in rows (0 for linear global KV).
  uint ring_rows;
};

// Parameters for Q/K/V/R head normalization, L2 clipping and log scaling.
struct Ink2QkvrParam {
  // Active token count and head-major Q row stride (padded to 64 for prefill).
  uint rows, q_stride;
  // Position of row 0 in single-state mode.
  uint pos0;
  // Ring capacity in rows in single-state mode (0 for global KV).
  uint ring_rows;
  // Nonzero on global layers (5, 11, 17, 23) to apply log scaling tau.
  uint is_global;
  // Nonzero to read per-row KV targets instead of single-state K/V buffers.
  uint batched;
  // Log2 of tokens per KV page (0 for flat or ring KV buffers).
  uint page_shift;
  // Byte offsets of this layer's K and V slices within each KV page.
  uint k_slice_off, v_slice_off;
  // Nonzero to keep existing global KV rows untouched during exact replay.
  uint skip_kv;
};

// Parameters for FlashDecoding attention over sliding or global KV.
struct Ink2AttendDecodeParam {
  // Active token count, head-major Q row stride, row-0 position, ring capacity.
  uint rows, q_stride, pos0, ring_rows;
  // Sliding window size (1024 on sliding layers, 0 on global layers).
  uint window;
  // Number of KV partitions per (row, kv_head) and max partitions stride.
  uint nparts, part_stride;
  // Nonzero to read per-row Ink2KvTarget records instead of single-state KV.
  uint batched;
  // Log2 of tokens per KV page (0 for flat or ring KV buffers).
  uint page_shift;
  // Byte offsets of this layer's K and V slices within each KV page.
  uint k_slice_off, v_slice_off;
};

// Parameters for tiled MPP FlashAttention prefill over a contiguous chunk.
struct Ink2AttendPrefillParam {
  // Active query rows, head-major Q row stride (multiple of 64), row-0 pos.
  uint rows, q_stride, pos0;
  // Ring capacity in rows (0 for global KV).
  uint ring_rows;
  // Sliding window size (1024 on sliding layers, 0 on global layers).
  uint window;
  // Log2 of tokens per KV page (0 for flat or ring KV buffers).
  uint page_shift;
  // Byte offsets of this layer's K and V slices within each KV page.
  uint k_slice_off, v_slice_off;
};

// Parameters for dequantizing a contiguous slice of packed FP8 KV rows into
// BF16 prefill slab buffers.
struct Ink2Fp8DequantParam {
  // First row index in the source FP8 KV buffers.
  uint start_row;
  // Number of rows to dequantize into destination rows 0..n_rows-1.
  uint n_rows;
  // Log2 of tokens per KV page (0 for flat or ring KV buffers).
  uint page_shift;
  // Byte offsets of this layer's K and V slices within each KV page.
  uint k_slice_off, v_slice_off;
};

// Parameters for one slab of multi-slab global FlashAttention prefill.
struct Ink2AttendSlabParam {
  // Active query rows, head-major Q row stride, position of query row 0.
  uint rows, q_stride, pos0;
  // Global key position of slab row 0 and number of valid rows in the slab.
  uint k_start, k_count;
  // Nonzero on the first slab (zero-init state) and last slab (apply sink/gate).
  uint is_first, is_last;
};

// Parameters for MoE top-8 routing.
struct Ink2RouteParam {
  // Active token count, total experts (128), selected experts per token (8).
  uint rows, experts, topk;
  // Routing weight multiplier (8.0).
  float scale;
};

// One grouped-expert work tile: up to 64 consecutive (token, slot) pairs
// assigned to one expert.
struct Ink2MoeTile {
  // Expert index (0..127), first pair index, and pair count in this tile.
  uint expert, start, count, pad;
};

// Device pointers for one routed expert's weight and scale tensors.
struct Ink2ExpertRef {
  // Packed gate/up matrix and block scales for this expert.
  device const uchar *w13;
  device const uchar *s13;
  // Packed down matrix and block scales for this expert.
  device const uchar *w2;
  device const uchar *s2;
};

// Parameters for NVFP4 and MXFP8 MoE matvec/matmul kernels.
struct Ink2MoeParam {
  // Number of output rows (N) and input columns (K) per expert matrix.
  uint n, k;
  // Total active (token, slot) pairs across the batch, and total tiles.
  uint npairs, ntiles;
  // Softcap values for gate (4.0) and up (25.0) in w13.
  float gate_cap, up_cap;
};

// Parameters for MoE token combine across top-8 routed pairs.
struct Ink2MoeCombineParam {
  // Active token count, hidden width (2304), selected experts per token (8).
  uint rows, dim, topk;
};

// Parameters for logit softcap (30 * tanh(x / 30)).
struct Ink2SoftcapParam {
  // Active token count, unpadded vocabulary size, row stride in floats.
  uint rows, vocab, stride;
  // Softcap bound (30.0).
  float cap;
};

// Softcapped SwiGLU (modeling_inkling2.py Inkling2SoftcappedSwiGLU): sigmoid
// sees the raw uncapped gate while gate and up are softcapped separately.
inline float ink2_softcapped_swiglu(float gate, float up, float gate_cap, float up_cap) {
  float s = sigm(gate);
  float gc = gate_cap * tanh(clamp(gate / gate_cap, -16.0f, 16.0f));
  float uc = up_cap * tanh(clamp(up / up_cap, -16.0f, 16.0f));
  return bf(gc * s * uc);
}

// Encodes one float into a finite FP8 E4M3 byte with round-to-nearest-even,
// clamped to [-448, 448] so NaN codes are never emitted.
inline uchar ink2_fp8_encode(float v) {
  uint sign = (as_type<uint>(v) >> INK2_FP8_SIGN_SHIFT) & INK2_FP8_SIGN_MASK;
  float a = min(fabs(v), INK2_FP8_MAX_VAL);
  if (a < INK2_FP8_MIN_NORMAL) return uchar(sign | uint(rint(a * INK2_FP8_SUBNORMAL_INV)));
  int e = int((as_type<uint>(a) >> INK2_F32_EXP_SHIFT) & INK2_F32_EXP_MASK) - int(INK2_F32_EXP_BIAS);
  float scaled = a * as_type<float>(uint(int(INK2_FP8_MANT_BITS) - e + int(INK2_F32_EXP_BIAS)) << INK2_F32_EXP_SHIFT);
  uint q = uint(rint(scaled));
  uint code = (uint(e + int(INK2_FP8_EXP_BIAS)) << INK2_FP8_MANT_BITS) + (q - INK2_FP8_MANT_BASE);
  return uchar(sign | min(code, INK2_FP8_MAX_CODE));
}

// Computes the FP16 per-head scale (multiplied by 256 to cancel fp8x4's 2^-8)
// from a head's maximum absolute magnitude.
inline half ink2_fp8_head_scale256(float amax) {
  if (!(amax > 0.0f)) return half(0.0f);
  return half(clamp(amax * INK2_FP8_SCALE_RATIO, INK2_HALF_MIN_NORMAL, INK2_HALF_MAX_VAL));
}

// Embedding lookup plus weighted RMSNorm (modeling_inkling2.py
// Inkling2NormedEmbedding). Rows with id < 0 are skipped (image placeholders).
// One threadgroup per row.
kernel void ink2_embed_norm(device const ushort *table [[buffer(0)]],
                            device const int *ids [[buffer(1)]],
                            device const float *weight [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant Ink2NormParam &p [[buffer(4)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  int id = ids[row];
  if (id < 0) return;
  device const ushort *src = table + (ulong)uint(id) * p.dim;
  device float *dst = out + (ulong)row * p.dim;
  float sq = 0.0f;
  for (uint i = t; i < p.dim; i += nt) {
    float v = bf16f(src[i]);
    sq += v * v;
  }
  float inv = rsqrt(tg_sum(sq, tmp, t, nt) / float(p.dim) + p.eps);
  for (uint i = t; i < p.dim; i += nt) {
    float v = weight[i] * (bf16f(src[i]) * inv);
    dst[i] = p.round ? bf(v) : v;
  }
}

// Unscaled FP8 E4M3 code (true value times 2^-8); fold 2^8 into outer scale.
inline float ink2_fp8_raw(uchar b) {
  return float(as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))));
}

// Unscaled eight FP4 E2M1 codes (true values times 2^-14); fold 2^14 into outer scale.
inline void ink2_fp4x8_raw(uint u, thread float4 &a, thread float4 &b) {
  half2 h0 = e2m1x2((u & 0xFu) | ((u & 0xF0u) << 12));
  half2 h1 = e2m1x2(((u >> 8) & 0xFu) | ((u & 0xF000u) << 4));
  half2 h2 = e2m1x2(((u >> 16) & 0xFu) | ((u >> 4) & 0xF0000u));
  half2 h3 = e2m1x2(((u >> 24) & 0xFu) | ((u >> 12) & 0xF0000u));
  a = float4(float2(h0), float2(h1));
  b = float4(float2(h2), float2(h3));
}

// Weighted RMSNorm over rows of `dim` floats. One threadgroup per row.
// Caches float4 inputs in registers so each row is read from memory once.
kernel void ink2_rmsnorm(device const float *x [[buffer(0)]],
                         device const float *weight [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant Ink2NormParam &p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint nt [[threads_per_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  x += (ulong)row * p.dim;
  y += (ulong)row * p.dim;
  uint dim4 = p.dim / 4u;
  if ((p.dim & 3u) == 0u && dim4 <= INK2_ROW_MAX_V4 * nt) {
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *w4 = (device const float4 *)weight;
    device float4 *y4 = (device float4 *)y;
    float4 v0 = t < dim4 ? x4[t] : float4(0.0f);
    float4 v1 = t + nt < dim4 ? x4[t + nt] : float4(0.0f);
    float4 v2 = t + 2u * nt < dim4 ? x4[t + 2u * nt] : float4(0.0f);
    float sq = dot(v0, v0) + dot(v1, v1) + dot(v2, v2);
    sq = simd_sum(sq);
    if (lane == 0u) tmp[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    uint nsgs = (nt + INK2_SIMD - 1u) / INK2_SIMD;
    for (uint s = 0u; s < nsgs; s++) tot += tmp[s];
    float inv = rsqrt(tot / float(p.dim) + p.eps);
    if (t < dim4) {
      float4 o = w4[t] * (v0 * inv);
      y4[t] = p.round ? float4(bf(o.x), bf(o.y), bf(o.z), bf(o.w)) : o;
    }
    if (t + nt < dim4) {
      float4 o = w4[t + nt] * (v1 * inv);
      y4[t + nt] = p.round ? float4(bf(o.x), bf(o.y), bf(o.z), bf(o.w)) : o;
    }
    if (t + 2u * nt < dim4) {
      float4 o = w4[t + 2u * nt] * (v2 * inv);
      y4[t + 2u * nt] = p.round ? float4(bf(o.x), bf(o.y), bf(o.z), bf(o.w)) : o;
    }
    return;
  }
  float sq = 0.0f;
  for (uint i = t; i < p.dim; i += nt) sq += x[i] * x[i];
  float inv = rsqrt(tg_sum(sq, tmp, t, nt) / float(p.dim) + p.eps);
  for (uint i = t; i < p.dim; i += nt) {
    float v = weight[i] * (x[i] * inv);
    y[i] = p.round ? bf(v) : v;
  }
}

// Block Attention Residuals (modeling_inkling2.py Inkling2BlockAttentionResidual
// and modular_inkling2_loop.py Inkling2LoopMessageAttentionResidual).
// Stacks `nblocks` completed blocks and `partial`, computes all block RMS norms
// and query dot products in a single pass with blocks cached in registers, and
// writes all `nqueries` outputs in two barriers total. One threadgroup per row.
kernel void ink2_attn_res(device const float *blocks [[buffer(0)]],
                          device const float *partial [[buffer(1)]],
                          device const float *queries [[buffer(2)]],
                          device float *out [[buffer(3)]],
                          constant Ink2AttnResParam &p [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint nt [[threads_per_threadgroup]]) {
  threadgroup float sm_sq[INK2_MAX_RES_BLOCKS][INK2_ROW_SGS];
  threadgroup float sm_dot[INK2_MAX_RES_QUERIES][INK2_MAX_RES_BLOCKS][INK2_ROW_SGS];
  threadgroup float eff_w[INK2_MAX_RES_QUERIES][INK2_MAX_RES_BLOCKS];

  uint total = p.nblocks + 1u;
  uint dim4 = p.dim / 4u;
  uint nsgs = (nt + INK2_SIMD - 1u) / INK2_SIMD;
  uint i0 = t, i1 = t + nt, i2 = t + 2u * nt;

  // Load up to 5 stacked blocks once into registers (at most 3 float4s/thread).
  float4 b0_0 = 0, b0_1 = 0, b0_2 = 0;
  float4 b1_0 = 0, b1_1 = 0, b1_2 = 0;
  float4 b2_0 = 0, b2_1 = 0, b2_2 = 0;
  float4 b3_0 = 0, b3_1 = 0, b3_2 = 0;
  float4 b4_0 = 0, b4_1 = 0, b4_2 = 0;

#define INK2_AR_LOAD_BLK(B, V0, V1, V2)                                                \
  if ((B) < total) {                                                                   \
    device const float4 *src = (device const float4 *)(                                \
        (B) < p.nblocks ? blocks + ((ulong)(B) * p.block_stride + row) * p.dim         \
                        : partial + (ulong)row * p.dim);                               \
    if (i0 < dim4) V0 = src[i0];                                                       \
    if (i1 < dim4) V1 = src[i1];                                                       \
    if (i2 < dim4) V2 = src[i2];                                                       \
    float sq = simd_sum(dot(V0, V0) + dot(V1, V1) + dot(V2, V2));                      \
    if (lane == 0u) sm_sq[B][sg] = sq;                                                 \
  }
  INK2_AR_LOAD_BLK(0u, b0_0, b0_1, b0_2);
  INK2_AR_LOAD_BLK(1u, b1_0, b1_1, b1_2);
  INK2_AR_LOAD_BLK(2u, b2_0, b2_1, b2_2);
  INK2_AR_LOAD_BLK(3u, b3_0, b3_1, b3_2);
  INK2_AR_LOAD_BLK(4u, b4_0, b4_1, b4_2);
#undef INK2_AR_LOAD_BLK

  // Compute raw query-block dot products in the same pass before the first barrier.
#define INK2_AR_DOT_Q(Q)                                                               \
  if ((Q) < p.nqueries) {                                                              \
    device const float4 *qv = (device const float4 *)(queries + (ulong)(Q) * p.dim);   \
    float4 q0 = i0 < dim4 ? qv[i0] : float4(0.0f);                                     \
    float4 q1 = i1 < dim4 ? qv[i1] : float4(0.0f);                                     \
    float4 q2 = i2 < dim4 ? qv[i2] : float4(0.0f);                                     \
    if (0u < total) { float d = simd_sum(dot(q0, b0_0) + dot(q1, b0_1) + dot(q2, b0_2)); if (lane == 0u) sm_dot[Q][0][sg] = d; } \
    if (1u < total) { float d = simd_sum(dot(q0, b1_0) + dot(q1, b1_1) + dot(q2, b1_2)); if (lane == 0u) sm_dot[Q][1][sg] = d; } \
    if (2u < total) { float d = simd_sum(dot(q0, b2_0) + dot(q1, b2_1) + dot(q2, b2_2)); if (lane == 0u) sm_dot[Q][2][sg] = d; } \
    if (3u < total) { float d = simd_sum(dot(q0, b3_0) + dot(q1, b3_1) + dot(q2, b3_2)); if (lane == 0u) sm_dot[Q][3][sg] = d; } \
    if (4u < total) { float d = simd_sum(dot(q0, b4_0) + dot(q1, b4_1) + dot(q2, b4_2)); if (lane == 0u) sm_dot[Q][4][sg] = d; } \
  }
  INK2_AR_DOT_Q(0u);
  INK2_AR_DOT_Q(1u);
  INK2_AR_DOT_Q(2u);
  INK2_AR_DOT_Q(3u);
#undef INK2_AR_DOT_Q

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t == 0u) {
    float inv_rms[INK2_MAX_RES_BLOCKS];
    float scale = rsqrt(float(p.dim));
    for (uint b = 0u; b < total; b++) {
      float tot = 0.0f;
      for (uint s = 0u; s < nsgs; s++) tot += sm_sq[b][s];
      inv_rms[b] = rsqrt(tot / float(p.dim) + p.eps);
    }
    for (uint q = 0u; q < p.nqueries; q++) {
      float sc[INK2_MAX_RES_BLOCKS];
      float mx = -INFINITY;
      for (uint b = 0u; b < total; b++) {
        float tot = 0.0f;
        for (uint s = 0u; s < nsgs; s++) tot += sm_dot[q][b][s];
        sc[b] = tot * inv_rms[b] * scale;
        mx = max(mx, sc[b]);
      }
      float sum = 0.0f;
      float w[INK2_MAX_RES_BLOCKS];
      for (uint b = 0u; b < total; b++) {
        w[b] = exp(sc[b] - mx);
        sum += w[b];
      }
      float inv_sum = 1.0f / sum;
      for (uint b = 0u; b < total; b++) eff_w[q][b] = (w[b] * inv_sum) * inv_rms[b];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#define INK2_AR_EMIT_Q(Q)                                                              \
  if ((Q) < p.nqueries) {                                                              \
    float w0 = eff_w[Q][0], w1 = eff_w[Q][1];                                          \
    float4 o0 = w0 * b0_0 + w1 * b1_0;                                                 \
    float4 o1 = w0 * b0_1 + w1 * b1_1;                                                 \
    float4 o2 = w0 * b0_2 + w1 * b1_2;                                                 \
    if (2u < total) { float w2 = eff_w[Q][2]; o0 += w2 * b2_0; o1 += w2 * b2_1; o2 += w2 * b2_2; } \
    if (3u < total) { float w3 = eff_w[Q][3]; o0 += w3 * b3_0; o1 += w3 * b3_1; o2 += w3 * b3_2; } \
    if (4u < total) { float w4 = eff_w[Q][4]; o0 += w4 * b4_0; o1 += w4 * b4_1; o2 += w4 * b4_2; } \
    device float4 *dst =                                                               \
        (device float4 *)(out + ((ulong)(Q) * p.out_row_stride + row) * p.dim);        \
    if (i0 < dim4) dst[i0] = o0;                                                       \
    if (i1 < dim4) dst[i1] = o1;                                                       \
    if (i2 < dim4) dst[i2] = o2;                                                       \
  }
  INK2_AR_EMIT_Q(0u);
  INK2_AR_EMIT_Q(1u);
  INK2_AR_EMIT_Q(2u);
  INK2_AR_EMIT_Q(3u);
#undef INK2_AR_EMIT_Q
}

// Fused Block Attention Residuals and weighted BF16-rounded RMSNorm for 1 query
// (out0, norm_w0) or 3 queries (global layers: out0/1/2, norm_w0/1/2).
// Grid: rows threadgroups of 256 threads.
kernel void ink2_attn_res_rmsnorm(device const float *blocks [[buffer(0)]],
                                  device const float *partial [[buffer(1)]],
                                  device const float *queries [[buffer(2)]],
                                  device const float *norm_w0 [[buffer(3)]],
                                  device const float *norm_w1 [[buffer(4)]],
                                  device const float *norm_w2 [[buffer(5)]],
                                  device float *out0 [[buffer(6)]],
                                  device float *out1 [[buffer(7)]],
                                  device float *out2 [[buffer(8)]],
                                  constant Ink2AttnResParam &p [[buffer(9)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint nt [[threads_per_threadgroup]]) {
  threadgroup float sm_sq[INK2_MAX_RES_BLOCKS][INK2_ROW_SGS];
  threadgroup float sm_dot[3][INK2_MAX_RES_BLOCKS][INK2_ROW_SGS];
  threadgroup float eff_w[3][INK2_MAX_RES_BLOCKS];
  threadgroup float sm_out_sq[3][INK2_ROW_SGS];

  uint total = p.nblocks + 1u;
  uint dim4 = p.dim / 4u;
  uint nsgs = (nt + INK2_SIMD - 1u) / INK2_SIMD;
  uint i0 = t, i1 = t + nt, i2 = t + 2u * nt;

  float4 b0_0 = 0, b0_1 = 0, b0_2 = 0;
  float4 b1_0 = 0, b1_1 = 0, b1_2 = 0;
  float4 b2_0 = 0, b2_1 = 0, b2_2 = 0;
  float4 b3_0 = 0, b3_1 = 0, b3_2 = 0;
  float4 b4_0 = 0, b4_1 = 0, b4_2 = 0;

#define INK2_ARN_LOAD_BLK(B, V0, V1, V2)                                               \
  if ((B) < total) {                                                                   \
    device const float4 *src = (device const float4 *)(                                \
        (B) < p.nblocks ? blocks + ((ulong)(B) * p.block_stride + row) * p.dim         \
                        : partial + (ulong)row * p.dim);                               \
    if (i0 < dim4) V0 = src[i0];                                                       \
    if (i1 < dim4) V1 = src[i1];                                                       \
    if (i2 < dim4) V2 = src[i2];                                                       \
    float sq = simd_sum(dot(V0, V0) + dot(V1, V1) + dot(V2, V2));                      \
    if (lane == 0u) sm_sq[B][sg] = sq;                                                 \
  }
  INK2_ARN_LOAD_BLK(0u, b0_0, b0_1, b0_2);
  INK2_ARN_LOAD_BLK(1u, b1_0, b1_1, b1_2);
  INK2_ARN_LOAD_BLK(2u, b2_0, b2_1, b2_2);
  INK2_ARN_LOAD_BLK(3u, b3_0, b3_1, b3_2);
  INK2_ARN_LOAD_BLK(4u, b4_0, b4_1, b4_2);
#undef INK2_ARN_LOAD_BLK

#define INK2_ARN_DOT_Q(Q)                                                              \
  if ((Q) < p.nqueries) {                                                              \
    device const float4 *qv = (device const float4 *)(queries + (ulong)(Q) * p.dim);   \
    float4 q0 = i0 < dim4 ? qv[i0] : float4(0.0f);                                     \
    float4 q1 = i1 < dim4 ? qv[i1] : float4(0.0f);                                     \
    float4 q2 = i2 < dim4 ? qv[i2] : float4(0.0f);                                     \
    if (0u < total) { float d = simd_sum(dot(q0, b0_0) + dot(q1, b0_1) + dot(q2, b0_2)); if (lane == 0u) sm_dot[Q][0][sg] = d; } \
    if (1u < total) { float d = simd_sum(dot(q0, b1_0) + dot(q1, b1_1) + dot(q2, b1_2)); if (lane == 0u) sm_dot[Q][1][sg] = d; } \
    if (2u < total) { float d = simd_sum(dot(q0, b2_0) + dot(q1, b2_1) + dot(q2, b2_2)); if (lane == 0u) sm_dot[Q][2][sg] = d; } \
    if (3u < total) { float d = simd_sum(dot(q0, b3_0) + dot(q1, b3_1) + dot(q2, b3_2)); if (lane == 0u) sm_dot[Q][3][sg] = d; } \
    if (4u < total) { float d = simd_sum(dot(q0, b4_0) + dot(q1, b4_1) + dot(q2, b4_2)); if (lane == 0u) sm_dot[Q][4][sg] = d; } \
  }
  INK2_ARN_DOT_Q(0u);
  INK2_ARN_DOT_Q(1u);
  INK2_ARN_DOT_Q(2u);
#undef INK2_ARN_DOT_Q

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t == 0u) {
    float inv_rms[INK2_MAX_RES_BLOCKS];
    float scale = rsqrt(float(p.dim));
    for (uint b = 0u; b < total; b++) {
      float tot = 0.0f;
      for (uint s = 0u; s < nsgs; s++) tot += sm_sq[b][s];
      inv_rms[b] = rsqrt(tot / float(p.dim) + p.eps);
    }
    for (uint q = 0u; q < p.nqueries; q++) {
      float sc[INK2_MAX_RES_BLOCKS];
      float mx = -INFINITY;
      for (uint b = 0u; b < total; b++) {
        float tot = 0.0f;
        for (uint s = 0u; s < nsgs; s++) tot += sm_dot[q][b][s];
        sc[b] = tot * inv_rms[b] * scale;
        mx = max(mx, sc[b]);
      }
      float sum = 0.0f;
      float w[INK2_MAX_RES_BLOCKS];
      for (uint b = 0u; b < total; b++) {
        w[b] = exp(sc[b] - mx);
        sum += w[b];
      }
      float inv_sum = 1.0f / sum;
      for (uint b = 0u; b < total; b++) eff_w[q][b] = (w[b] * inv_sum) * inv_rms[b];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Combine in registers and compute RMSNorm square sums for all queries before one barrier.
#define INK2_ARN_COMB(Q, O0, O1, O2)                                                   \
  {                                                                                    \
    float w0 = eff_w[Q][0], w1 = eff_w[Q][1];                                          \
    O0 = w0 * b0_0 + w1 * b1_0;                                                        \
    O1 = w0 * b0_1 + w1 * b1_1;                                                        \
    O2 = w0 * b0_2 + w1 * b1_2;                                                        \
    if (2u < total) { float w2 = eff_w[Q][2]; O0 += w2 * b2_0; O1 += w2 * b2_1; O2 += w2 * b2_2; } \
    if (3u < total) { float w3 = eff_w[Q][3]; O0 += w3 * b3_0; O1 += w3 * b3_1; O2 += w3 * b3_2; } \
    if (4u < total) { float w4 = eff_w[Q][4]; O0 += w4 * b4_0; O1 += w4 * b4_1; O2 += w4 * b4_2; } \
    float osq = simd_sum(dot(O0, O0) + dot(O1, O1) + dot(O2, O2));                     \
    if (lane == 0u) sm_out_sq[Q][sg] = osq;                                            \
  }
  float4 y0_0 = 0, y0_1 = 0, y0_2 = 0;
  float4 y1_0 = 0, y1_1 = 0, y1_2 = 0;
  float4 y2_0 = 0, y2_1 = 0, y2_2 = 0;
  INK2_ARN_COMB(0u, y0_0, y0_1, y0_2);
  if (p.nqueries > 1u) INK2_ARN_COMB(1u, y1_0, y1_1, y1_2);
  if (p.nqueries > 2u) INK2_ARN_COMB(2u, y2_0, y2_1, y2_2);
#undef INK2_ARN_COMB

  threadgroup_barrier(mem_flags::mem_threadgroup);

#define INK2_ARN_STORE(Q, NW, DST, O0, O1, O2)                                         \
  {                                                                                    \
    float tot = 0.0f;                                                                  \
    for (uint s = 0u; s < nsgs; s++) tot += sm_out_sq[Q][s];                           \
    float inv = rsqrt(tot / float(p.dim) + p.eps);                                     \
    device const float4 *nw4 = (device const float4 *)(NW);                            \
    device float4 *dst4 = (device float4 *)((DST) + (ulong)row * p.dim);               \
    if (i0 < dim4) { float4 v = nw4[i0] * (O0 * inv); dst4[i0] = float4(bf(v.x), bf(v.y), bf(v.z), bf(v.w)); } \
    if (i1 < dim4) { float4 v = nw4[i1] * (O1 * inv); dst4[i1] = float4(bf(v.x), bf(v.y), bf(v.z), bf(v.w)); } \
    if (i2 < dim4) { float4 v = nw4[i2] * (O2 * inv); dst4[i2] = float4(bf(v.x), bf(v.y), bf(v.z), bf(v.w)); } \
  }
  INK2_ARN_STORE(0u, norm_w0, out0, y0_0, y0_1, y0_2);
  if (p.nqueries > 1u) INK2_ARN_STORE(1u, norm_w1, out1, y1_0, y1_1, y1_2);
  if (p.nqueries > 2u) INK2_ARN_STORE(2u, norm_w2, out2, y2_0, y2_1, y2_2);
#undef INK2_ARN_STORE
}

// Parameters for 3-way loop message controller concatenation, down-proj,
// gate apply and weighted RMSNorm across Q, K and V streams.
struct Ink2Msg3Param {
  // Active token count, hidden width, gate rank, row stride of h/m slices.
  uint rows, dim, rank, h_stride_rows;
  // Row stride of m slices (in rows), nonzero if h has 3 distinct slices (global).
  uint m_stride_rows, distinct_h;
  // Unweighted RMSNorm epsilon.
  float eps;
};

// 3-way weighted BF16-rounded RMSNorm across Q, K and V streams (grid.y = 0..2).
// Grid: (rows, 3, 1). Threadgroup: 256 threads.
kernel void ink2_rmsnorm_3(device const float *x0 [[buffer(0)]],
                           device const float *w0 [[buffer(1)]],
                           device float *y0 [[buffer(2)]],
                           device const float *x1 [[buffer(3)]],
                           device const float *w1 [[buffer(4)]],
                           device float *y1 [[buffer(5)]],
                           device const float *x2 [[buffer(6)]],
                           device const float *w2 [[buffer(7)]],
                           device float *y2 [[buffer(8)]],
                           constant Ink2NormParam &p [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint2 nt_v [[threads_per_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  uint row = tg.x, idx = tg.y, nt = nt_v.x;
  device const float *x = idx == 0u ? x0 : (idx == 1u ? x1 : x2);
  device const float *w = idx == 0u ? w0 : (idx == 1u ? w1 : w2);
  device float *y = idx == 0u ? y0 : (idx == 1u ? y1 : y2);
  x += (ulong)row * p.dim;
  y += (ulong)row * p.dim;
  uint dim4 = p.dim / 4u;
  device const float4 *x4 = (device const float4 *)x;
  device const float4 *w4 = (device const float4 *)w;
  device float4 *y4 = (device float4 *)y;
  float4 v0 = t < dim4 ? x4[t] : float4(0.0f);
  float4 v1 = t + nt < dim4 ? x4[t + nt] : float4(0.0f);
  float4 v2 = t + 2u * nt < dim4 ? x4[t + 2u * nt] : float4(0.0f);
  float sq = simd_sum(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
  if (lane == 0u) tmp[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  uint nsgs = (nt + INK2_SIMD - 1u) / INK2_SIMD;
  for (uint s = 0u; s < nsgs; s++) tot += tmp[s];
  float inv = rsqrt(tot / float(p.dim) + p.eps);
  if (t < dim4) {
    float4 o = w4[t] * (v0 * inv);
    y4[t] = p.round ? float4(bf(o.x), bf(o.y), bf(o.z), bf(o.w)) : o;
  }
  if (t + nt < dim4) {
    float4 o = w4[t + nt] * (v1 * inv);
    y4[t + nt] = p.round ? float4(bf(o.x), bf(o.y), bf(o.z), bf(o.w)) : o;
  }
  if (t + 2u * nt < dim4) {
    float4 o = w4[t + 2u * nt] * (v2 * inv);
    y4[t + 2u * nt] = p.round ? float4(bf(o.x), bf(o.y), bf(o.z), bf(o.w)) : o;
  }
}

// 3-way loop message input concatenation and normalization for Q, K and V
// controllers into cat[stream][row][2 * dim]. Grid: (rows, 3, 1), TG: 256.
kernel void ink2_msg_cat_norm_3(device const float *h [[buffer(0)]],
                                device const float *m [[buffer(1)]],
                                device float *cat [[buffer(2)]],
                                constant Ink2Msg3Param &p [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint2 nt_v [[threads_per_threadgroup]]) {
  threadgroup float tmp_h[INK2_ROW_SGS];
  threadgroup float tmp_m[INK2_ROW_SGS];
  uint row = tg.x, s = tg.y, nt = nt_v.x;
  uint h_slice = p.distinct_h ? s : 0u;
  device const float4 *hr =
      (device const float4 *)(h + ((ulong)h_slice * p.h_stride_rows + row) * p.dim);
  device const float4 *mr =
      (device const float4 *)(m + ((ulong)s * p.m_stride_rows + row) * p.dim);
  device float4 *dst =
      (device float4 *)(cat + ((ulong)s * p.rows + row) * (2u * p.dim));
  uint dim4 = p.dim / 4u;
  float4 h0 = t < dim4 ? hr[t] : float4(0.0f);
  float4 h1 = t + nt < dim4 ? hr[t + nt] : float4(0.0f);
  float4 h2 = t + 2u * nt < dim4 ? hr[t + 2u * nt] : float4(0.0f);
  float4 m0 = t < dim4 ? mr[t] : float4(0.0f);
  float4 m1 = t + nt < dim4 ? mr[t + nt] : float4(0.0f);
  float4 m2 = t + 2u * nt < dim4 ? mr[t + 2u * nt] : float4(0.0f);
  float sq_h = simd_sum(dot(h0, h0) + dot(h1, h1) + dot(h2, h2));
  float sq_m = simd_sum(dot(m0, m0) + dot(m1, m1) + dot(m2, m2));
  if (lane == 0u) tmp_h[sg] = sq_h, tmp_m[sg] = sq_m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float th = 0.0f, tm = 0.0f;
  uint nsgs = (nt + INK2_SIMD - 1u) / INK2_SIMD;
  for (uint i = 0u; i < nsgs; i++) th += tmp_h[i], tm += tmp_m[i];
  float inv_h = rsqrt(th / float(p.dim) + p.eps);
  float inv_m = rsqrt(tm / float(p.dim) + p.eps);
  if (t < dim4) {
    float4 oh = h0 * inv_h, om = m0 * inv_m;
    dst[t] = float4(bf(oh.x), bf(oh.y), bf(oh.z), bf(oh.w));
    dst[dim4 + t] = float4(bf(om.x), bf(om.y), bf(om.z), bf(om.w));
  }
  if (t + nt < dim4) {
    float4 oh = h1 * inv_h, om = m1 * inv_m;
    dst[t + nt] = float4(bf(oh.x), bf(oh.y), bf(oh.z), bf(oh.w));
    dst[dim4 + t + nt] = float4(bf(om.x), bf(om.y), bf(om.z), bf(om.w));
  }
  if (t + 2u * nt < dim4) {
    float4 oh = h2 * inv_h, om = m2 * inv_m;
    dst[t + 2u * nt] = float4(bf(oh.x), bf(oh.y), bf(oh.z), bf(oh.w));
    dst[dim4 + t + 2u * nt] = float4(bf(om.x), bf(om.y), bf(om.z), bf(om.w));
  }
}

// 3-way loop message down projection (Q, K, V controllers with separate input
// slices cat[s][row][2*dim] -> g[s][row][rank]) for m = 1..8 with split = 8.
// Grid: (ceil(rank / 4), 3, 1), TG: 256.
kernel void ink2_msg_down_3(device const ushort *w0 [[buffer(0)]],
                            device const ushort *w1 [[buffer(1)]],
                            device const ushort *w2 [[buffer(2)]],
                            device const float *cat [[buffer(3)]],
                            device float *g_out [[buffer(4)]],
                            constant MVM &p [[buffer(5)]],
                            uint2 g [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[8][8];
  uint s = g.y;
  device const ushort *w = s == 0u ? w0 : (s == 1u ? w1 : w2);
  device const float *x = cat + (ulong)s * p.m * p.lda;
  device float *y = g_out + (ulong)s * p.m * p.ldy;
  uint row = (g.x * (8u / p.mv.split) + sg / p.mv.split) * 4u;
  uint chunks = p.mv.k / 8u;
  uint c_start = (sg % p.mv.split) * 32u + lane;
  uint c_step = 32u * p.mv.split;
  device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.mv.k);

  if (p.m == 1u) {
    float4 a0 = 0;
    if (row < p.mv.n) {
      device const float4 *xr = (device const float4 *)x;
      for (uint c = c_start; c < chunks; c += c_step) {
        uint4 q[4];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
        float4 x0 = xr[2u * c], x1 = xr[2u * c + 1u];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) {
          float4 d = bf16x4(q[r].xy) * x0 + bf16x4(q[r].zw) * x1;
          a0[r] += d.x + d.y + d.z + d.w;
        }
      }
    }
    mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
    if (p.mv.split > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg % p.mv.split) return;
    }
    mvm_emit_row(a0, 0u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    return;
  }

#define INK2_MD3_DOT(j, av)                                                             \
  {                                                                                     \
    device const float4 *xr = (device const float4 *)(x + (ulong)(j) * p.lda);          \
    float4 d = w0v * xr[2u * c] + w1v * xr[2u * c + 1u];                                \
    av[r] += d.x + d.y + d.z + d.w;                                                     \
  }

  if (p.m <= 4u) {
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (row < p.mv.n) {
      device const float4 *xr0 = (device const float4 *)x;
      device const float4 *xr1 = (device const float4 *)(x + p.lda);
      device const float4 *xr2 = (device const float4 *)(x + 2ul * p.lda);
      device const float4 *xr3 = (device const float4 *)(x + 3ul * p.lda);
      for (uint c = c_start; c < chunks; c += c_step) {
        uint4 q[4];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
        float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
        float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
        float4 x20 = (p.m > 2u) ? xr2[2u * c] : float4(0);
        float4 x21 = (p.m > 2u) ? xr2[2u * c + 1u] : float4(0);
        float4 x30 = (p.m > 3u) ? xr3[2u * c] : float4(0);
        float4 x31 = (p.m > 3u) ? xr3[2u * c + 1u] : float4(0);
#pragma unroll
        for (uint r = 0u; r < 4u; r++) {
          float4 w0v = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
          float4 d0 = w0v * x00 + w1v * x01;
          a0[r] += d0.x + d0.y + d0.z + d0.w;
          float4 d1 = w0v * x10 + w1v * x11;
          a1[r] += d1.x + d1.y + d1.z + d1.w;
          if (p.m > 2u) {
            float4 d2 = w0v * x20 + w1v * x21;
            a2[r] += d2.x + d2.y + d2.z + d2.w;
          }
          if (p.m > 3u) {
            float4 d3 = w0v * x30 + w1v * x31;
            a3[r] += d3.x + d3.y + d3.z + d3.w;
          }
        }
      }
    }
    mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
    mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
    if (p.m > 2u) mvm_reduce_row(a2, 2u, part, p.mv.split, sg, lane);
    if (p.m > 3u) mvm_reduce_row(a3, 3u, part, p.mv.split, sg, lane);
    if (p.mv.split > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg % p.mv.split) return;
    }
    mvm_emit_row(a0, 0u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    mvm_emit_row(a1, 1u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    if (p.m > 2u) mvm_emit_row(a2, 2u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    if (p.m > 3u) mvm_emit_row(a3, 3u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    return;
  }

  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  if (row < p.mv.n) {
    device const float4 *xr0 = (device const float4 *)x;
    device const float4 *xr1 = (device const float4 *)(x + p.lda);
    device const float4 *xr2 = (device const float4 *)(x + 2ul * p.lda);
    device const float4 *xr3 = (device const float4 *)(x + 3ul * p.lda);
    device const float4 *xr4 = (device const float4 *)(x + 4ul * p.lda);
    device const float4 *xr5 = (device const float4 *)(x + 5ul * p.lda);
    device const float4 *xr6 = (device const float4 *)(x + 6ul * p.lda);
    device const float4 *xr7 = (device const float4 *)(x + 7ul * p.lda);
    for (uint c = c_start; c < chunks; c += c_step) {
      uint4 q[4];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
      float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
      float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
      float4 x20 = xr2[2u * c], x21 = xr2[2u * c + 1u];
      float4 x30 = xr3[2u * c], x31 = xr3[2u * c + 1u];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
        float4 w0v = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
        float4 d0 = w0v * x00 + w1v * x01;
        a0[r] += d0.x + d0.y + d0.z + d0.w;
        float4 d1 = w0v * x10 + w1v * x11;
        a1[r] += d1.x + d1.y + d1.z + d1.w;
        float4 d2 = w0v * x20 + w1v * x21;
        a2[r] += d2.x + d2.y + d2.z + d2.w;
        float4 d3 = w0v * x30 + w1v * x31;
        a3[r] += d3.x + d3.y + d3.z + d3.w;
      }
      float4 x40 = xr4[2u * c], x41 = xr4[2u * c + 1u];
      float4 x50 = (p.m > 5u) ? xr5[2u * c] : float4(0);
      float4 x51 = (p.m > 5u) ? xr5[2u * c + 1u] : float4(0);
      float4 x60 = (p.m > 6u) ? xr6[2u * c] : float4(0);
      float4 x61 = (p.m > 6u) ? xr6[2u * c + 1u] : float4(0);
      float4 x70 = (p.m > 7u) ? xr7[2u * c] : float4(0);
      float4 x71 = (p.m > 7u) ? xr7[2u * c + 1u] : float4(0);
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
        float4 w0v = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
        float4 d4 = w0v * x40 + w1v * x41;
        a4[r] += d4.x + d4.y + d4.z + d4.w;
        if (p.m > 5u) {
          float4 d5 = w0v * x50 + w1v * x51;
          a5[r] += d5.x + d5.y + d5.z + d5.w;
        }
        if (p.m > 6u) {
          float4 d6 = w0v * x60 + w1v * x61;
          a6[r] += d6.x + d6.y + d6.z + d6.w;
        }
        if (p.m > 7u) {
          float4 d7 = w0v * x70 + w1v * x71;
          a7[r] += d7.x + d7.y + d7.z + d7.w;
        }
      }
    }
  }
  mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a2, 2u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a3, 3u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a4, 4u, part, p.mv.split, sg, lane);
  if (p.m > 5u) mvm_reduce_row(a5, 5u, part, p.mv.split, sg, lane);
  if (p.m > 6u) mvm_reduce_row(a6, 6u, part, p.mv.split, sg, lane);
  if (p.m > 7u) mvm_reduce_row(a7, 7u, part, p.mv.split, sg, lane);
  if (p.mv.split > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % p.mv.split) return;
  }
  mvm_emit_row(a0, 0u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  mvm_emit_row(a1, 1u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  mvm_emit_row(a2, 2u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  mvm_emit_row(a3, 3u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  mvm_emit_row(a4, 4u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  if (p.m > 5u) mvm_emit_row(a5, 5u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  if (p.m > 6u) mvm_emit_row(a6, 6u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  if (p.m > 7u) mvm_emit_row(a7, 7u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
#undef INK2_MD3_DOT
}

// 3-way loop message gate apply for Q, K and V streams (grid.z = 0..2).
// Grid: (ceil(dim / 32), ceil(rows / 8), 3). Threadgroup: 256 threads.
kernel void ink2_msg_gate_apply_3(device const float *h_base [[buffer(0)]],
                                  device const float *m_base [[buffer(1)]],
                                  device const float *g_base [[buffer(2)]],
                                  device const ushort *fw0 [[buffer(3)]],
                                  device const ushort *gw0 [[buffer(4)]],
                                  device const ushort *fw1 [[buffer(5)]],
                                  device const ushort *gw1 [[buffer(6)]],
                                  device const ushort *fw2 [[buffer(7)]],
                                  device const ushort *gw2 [[buffer(8)]],
                                  device float *out_base [[buffer(9)]],
                                  constant Ink2Msg3Param &p [[buffer(10)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint LANES_PER_CH = 8u, CH_PER_SG = INK2_SIMD / LANES_PER_CH,
                 CH_PER_TG = INK2_MV_SGS * CH_PER_SG, BF16_PER_UINT4 = 8u,
                 ROWS_PER_TG = INK2_MV_MAX_M,
                 TG_THREADS = INK2_MV_SGS * INK2_SIMD;
  threadgroup float gs[ROWS_PER_TG * INK2_MAX_GATE_RANK];
  uint s = tg.z;
  uint row0 = tg.y * ROWS_PER_TG;
  if (row0 >= p.rows) return;
  uint nr = min(ROWS_PER_TG, p.rows - row0);

  uint h_slice = p.distinct_h ? s : 0u;
  device const float *h = h_base + (ulong)h_slice * p.h_stride_rows * p.dim;
  device const float *m = m_base + (ulong)s * p.m_stride_rows * p.dim;
  device const float *g = g_base + (ulong)s * p.rows * p.rank;
  device const ushort *forget_w = s == 0u ? fw0 : (s == 1u ? fw1 : fw2);
  device const ushort *gain_w = s == 0u ? gw0 : (s == 1u ? gw1 : gw2);
  device float *out = out_base + (ulong)s * p.rows * p.dim;

  uint total_g = nr * p.rank;
  for (uint idx = t; idx < total_g; idx += TG_THREADS) {
    uint r = idx / p.rank;
    uint c = idx % p.rank;
    gs[r * INK2_MAX_GATE_RANK + c] = g[(ulong)(row0 + r) * p.rank + c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint ch = tg.x * CH_PER_TG + sg * CH_PER_SG + lane / LANES_PER_CH;
  uint chunk = lane & (LANES_PER_CH - 1u);
  if (ch >= p.dim) return;

  uint chunks = p.rank / BF16_PER_UINT4;
  device const uint4 *fw = (device const uint4 *)(forget_w + (ulong)ch * p.rank);
  device const uint4 *gw = (device const uint4 *)(gain_w + (ulong)ch * p.rank);
  if (nr == 1u) {
    float df0 = 0.0f, dg0 = 0.0f;
    for (uint c = chunk; c < chunks; c += LANES_PER_CH) {
      uint4 fq = fw[c], gq = gw[c];
      uint coff = c * BF16_PER_UINT4;
      float4 g0 = *(threadgroup const float4 *)(gs + coff);
      float4 g1 = *(threadgroup const float4 *)(gs + coff + 4u);
      float4 fd = bf16x4(fq.xy) * g0 + bf16x4(fq.zw) * g1;
      float4 gd = bf16x4(gq.xy) * g0 + bf16x4(gq.zw) * g1;
      df0 += fd.x + fd.y + fd.z + fd.w;
      dg0 += gd.x + gd.y + gd.z + gd.w;
    }
    for (uint off = LANES_PER_CH / 2u; off > 0u; off >>= 1u) {
      df0 += simd_shuffle_xor(df0, off);
      dg0 += simd_shuffle_xor(dg0, off);
    }
    if (chunk == 0u) {
      ulong oidx = (ulong)row0 * p.dim + ch;
      out[oidx] = (1.0f - tanh(df0)) * h[oidx] + tanh(dg0) * m[oidx];
    }
    return;
  }
  float df0 = 0.0f, df1 = 0.0f, df2 = 0.0f, df3 = 0.0f;
  float df4 = 0.0f, df5 = 0.0f, df6 = 0.0f, df7 = 0.0f;
  float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
  float dg4 = 0.0f, dg5 = 0.0f, dg6 = 0.0f, dg7 = 0.0f;
  for (uint c = chunk; c < chunks; c += LANES_PER_CH) {
    uint4 fq = fw[c], gq = gw[c];
    float4 fw0v = bf16x4(fq.xy), fw1v = bf16x4(fq.zw);
    float4 gw0v = bf16x4(gq.xy), gw1v = bf16x4(gq.zw);
    uint coff = c * BF16_PER_UINT4;
#define INK2_MG3_STEP(idx, dfv, dgv)                                                    \
  if (idx < nr) {                                                                       \
    float4 g0 = *(threadgroup const float4 *)(gs + idx * INK2_MAX_GATE_RANK + coff);    \
    float4 g1 = *(threadgroup const float4 *)(gs + idx * INK2_MAX_GATE_RANK + coff + 4u); \
    float4 fd = fw0v * g0 + fw1v * g1;                                                  \
    float4 gd = gw0v * g0 + gw1v * g1;                                                  \
    dfv += fd.x + fd.y + fd.z + fd.w;                                                   \
    dgv += gd.x + gd.y + gd.z + gd.w;                                                   \
  }
    INK2_MG3_STEP(0u, df0, dg0);
    INK2_MG3_STEP(1u, df1, dg1);
    INK2_MG3_STEP(2u, df2, dg2);
    INK2_MG3_STEP(3u, df3, dg3);
    INK2_MG3_STEP(4u, df4, dg4);
    INK2_MG3_STEP(5u, df5, dg5);
    INK2_MG3_STEP(6u, df6, dg6);
    INK2_MG3_STEP(7u, df7, dg7);
#undef INK2_MG3_STEP
  }
#define INK2_MG3_EMIT(idx, dfv, dgv)                                                    \
  if (idx < nr) {                                                                       \
    for (uint off = LANES_PER_CH / 2u; off > 0u; off >>= 1u) {                          \
      dfv += simd_shuffle_xor(dfv, off);                                                \
      dgv += simd_shuffle_xor(dgv, off);                                                \
    }                                                                                   \
    if (chunk == 0u) {                                                                  \
      ulong oidx = (ulong)(row0 + idx) * p.dim + ch;                                    \
      out[oidx] = (1.0f - tanh(dfv)) * h[oidx] + tanh(dgv) * m[oidx];                   \
    }                                                                                   \
  }
  INK2_MG3_EMIT(0u, df0, dg0);
  INK2_MG3_EMIT(1u, df1, dg1);
  INK2_MG3_EMIT(2u, df2, dg2);
  INK2_MG3_EMIT(3u, df3, dg3);
  INK2_MG3_EMIT(4u, df4, dg4);
  INK2_MG3_EMIT(5u, df5, dg5);
  INK2_MG3_EMIT(6u, df6, dg6);
  INK2_MG3_EMIT(7u, df7, dg7);
#undef INK2_MG3_EMIT
}

// Prepares loop controller input: concatenates unweighted-RMSNorm(h) and
// unweighted-RMSNorm(m), rounded to BF16, into [rows, 2 * dim] FP32 for down_proj.
// One threadgroup per row (256 threads, float4 vectorized).
kernel void ink2_msg_cat_norm(device const float *h [[buffer(0)]],
                              device const float *m [[buffer(1)]],
                              device float *cat [[buffer(2)]],
                              constant Ink2MsgGateParam &p [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint nt [[threads_per_threadgroup]]) {
  threadgroup float tmp_h[INK2_ROW_SGS];
  threadgroup float tmp_m[INK2_ROW_SGS];
  device const float4 *hr = (device const float4 *)(h + (ulong)row * p.dim);
  device const float4 *mr = (device const float4 *)(m + (ulong)row * p.dim);
  device float4 *dst = (device float4 *)(cat + (ulong)row * (2u * p.dim));
  uint dim4 = p.dim / 4u;
  float4 h0 = t < dim4 ? hr[t] : float4(0.0f);
  float4 h1 = t + nt < dim4 ? hr[t + nt] : float4(0.0f);
  float4 h2 = t + 2u * nt < dim4 ? hr[t + 2u * nt] : float4(0.0f);
  float4 m0 = t < dim4 ? mr[t] : float4(0.0f);
  float4 m1 = t + nt < dim4 ? mr[t + nt] : float4(0.0f);
  float4 m2 = t + 2u * nt < dim4 ? mr[t + 2u * nt] : float4(0.0f);
  float sq_h = simd_sum(dot(h0, h0) + dot(h1, h1) + dot(h2, h2));
  float sq_m = simd_sum(dot(m0, m0) + dot(m1, m1) + dot(m2, m2));
  if (lane == 0u) tmp_h[sg] = sq_h, tmp_m[sg] = sq_m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float th = 0.0f, tm = 0.0f;
  uint nsgs = (nt + INK2_SIMD - 1u) / INK2_SIMD;
  for (uint i = 0u; i < nsgs; i++) th += tmp_h[i], tm += tmp_m[i];
  float inv_h = rsqrt(th / float(p.dim) + p.eps);
  float inv_m = rsqrt(tm / float(p.dim) + p.eps);
  if (t < dim4) {
    float4 oh = h0 * inv_h, om = m0 * inv_m;
    dst[t] = float4(bf(oh.x), bf(oh.y), bf(oh.z), bf(oh.w));
    dst[dim4 + t] = float4(bf(om.x), bf(om.y), bf(om.z), bf(om.w));
  }
  if (t + nt < dim4) {
    float4 oh = h1 * inv_h, om = m1 * inv_m;
    dst[t + nt] = float4(bf(oh.x), bf(oh.y), bf(oh.z), bf(oh.w));
    dst[dim4 + t + nt] = float4(bf(om.x), bf(om.y), bf(om.z), bf(om.w));
  }
  if (t + 2u * nt < dim4) {
    float4 oh = h2 * inv_h, om = m2 * inv_m;
    dst[t + 2u * nt] = float4(bf(oh.x), bf(oh.y), bf(oh.z), bf(oh.w));
    dst[dim4 + t + 2u * nt] = float4(bf(om.x), bf(om.y), bf(om.z), bf(om.w));
  }
}

// Applies loop message gate (modular_inkling2_loop.py Inkling2LoopMessageGate):
// out = (1 - tanh(forget_w @ g)) * h + tanh(gain_w @ g) * m.
// `forget_w` and `gain_w` are BF16 [dim, rank] (rank a multiple of 8), `g` is
// FP32 [rows, rank]. Each threadgroup (8 simdgroups, 256 threads) handles 32
// channels (4 per simdgroup, 8 coalesced lanes per channel) across up to 8 rows,
// reading forget_w and gain_w once per 8-row group.
// Grid: x = ceil(dim / 32), y = ceil(rows / 8). Threadgroup: 256 threads.
kernel void ink2_msg_gate_apply(device const float *h [[buffer(0)]],
                                device const float *m [[buffer(1)]],
                                device const float *g [[buffer(2)]],
                                device const ushort *forget_w [[buffer(3)]],
                                device const ushort *gain_w [[buffer(4)]],
                                device float *out [[buffer(5)]],
                                constant Ink2MsgGateParam &p [[buffer(6)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint LANES_PER_CH = 8, CH_PER_SG = INK2_SIMD / LANES_PER_CH,
                 CH_PER_TG = INK2_MV_SGS * CH_PER_SG, BF16_PER_UINT4 = 8,
                 ROWS_PER_TG = INK2_MV_MAX_M,
                 TG_THREADS = INK2_MV_SGS * INK2_SIMD;
  threadgroup float gs[ROWS_PER_TG * INK2_MAX_GATE_RANK];
  uint row0 = tg.y * ROWS_PER_TG;
  if (row0 >= p.rows) return;
  uint nr = min(ROWS_PER_TG, p.rows - row0);
  uint total_g = nr * p.rank;
  for (uint idx = t; idx < total_g; idx += TG_THREADS) {
    uint r = idx / p.rank;
    uint c = idx % p.rank;
    gs[r * INK2_MAX_GATE_RANK + c] = g[(ulong)(row0 + r) * p.rank + c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint ch = tg.x * CH_PER_TG + sg * CH_PER_SG + lane / LANES_PER_CH;
  uint chunk = lane & (LANES_PER_CH - 1u);
  if (ch >= p.dim) return;

  uint chunks = p.rank / BF16_PER_UINT4;
  device const uint4 *fw = (device const uint4 *)(forget_w + (ulong)ch * p.rank);
  device const uint4 *gw = (device const uint4 *)(gain_w + (ulong)ch * p.rank);
  if (nr == 1u) {
    float df0 = 0.0f, dg0 = 0.0f;
    for (uint c = chunk; c < chunks; c += LANES_PER_CH) {
      uint4 fq = fw[c], gq = gw[c];
      uint coff = c * BF16_PER_UINT4;
      float4 g0 = *(threadgroup const float4 *)(gs + coff);
      float4 g1 = *(threadgroup const float4 *)(gs + coff + 4u);
      float4 fd = bf16x4(fq.xy) * g0 + bf16x4(fq.zw) * g1;
      float4 gd = bf16x4(gq.xy) * g0 + bf16x4(gq.zw) * g1;
      df0 += fd.x + fd.y + fd.z + fd.w;
      dg0 += gd.x + gd.y + gd.z + gd.w;
    }
    for (uint off = LANES_PER_CH / 2u; off > 0u; off >>= 1u) {
      df0 += simd_shuffle_xor(df0, off);
      dg0 += simd_shuffle_xor(dg0, off);
    }
    if (chunk == 0u) {
      ulong oidx = (ulong)row0 * p.dim + ch;
      out[oidx] = (1.0f - tanh(df0)) * h[oidx] + tanh(dg0) * m[oidx];
    }
    return;
  }
  float df0 = 0.0f, df1 = 0.0f, df2 = 0.0f, df3 = 0.0f;
  float df4 = 0.0f, df5 = 0.0f, df6 = 0.0f, df7 = 0.0f;
  float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
  float dg4 = 0.0f, dg5 = 0.0f, dg6 = 0.0f, dg7 = 0.0f;
  for (uint c = chunk; c < chunks; c += LANES_PER_CH) {
    uint4 fq = fw[c], gq = gw[c];
    float4 fw0 = bf16x4(fq.xy), fw1 = bf16x4(fq.zw);
    float4 gw0 = bf16x4(gq.xy), gw1 = bf16x4(gq.zw);
    uint coff = c * BF16_PER_UINT4;
#define INK2_MG_STEP(idx, dfv, dgv)                                                 \
  if (idx < nr) {                                                                   \
    float4 g0 = *(threadgroup const float4 *)(gs + idx * INK2_MAX_GATE_RANK + coff);\
    float4 g1 = *(threadgroup const float4 *)(gs + idx * INK2_MAX_GATE_RANK + coff + 4u); \
    float4 fd = fw0 * g0 + fw1 * g1;                                                \
    float4 gd = gw0 * g0 + gw1 * g1;                                                \
    dfv += fd.x + fd.y + fd.z + fd.w;                                               \
    dgv += gd.x + gd.y + gd.z + gd.w;                                               \
  }
    INK2_MG_STEP(0u, df0, dg0);
    INK2_MG_STEP(1u, df1, dg1);
    INK2_MG_STEP(2u, df2, dg2);
    INK2_MG_STEP(3u, df3, dg3);
    INK2_MG_STEP(4u, df4, dg4);
    INK2_MG_STEP(5u, df5, dg5);
    INK2_MG_STEP(6u, df6, dg6);
    INK2_MG_STEP(7u, df7, dg7);
#undef INK2_MG_STEP
  }
#define INK2_MG_EMIT(idx, dfv, dgv)                                                 \
  if (idx < nr) {                                                                   \
    for (uint off = LANES_PER_CH / 2u; off > 0u; off >>= 1u) {                      \
      dfv += simd_shuffle_xor(dfv, off);                                            \
      dgv += simd_shuffle_xor(dgv, off);                                            \
    }                                                                               \
    if (chunk == 0u) {                                                              \
      ulong oidx = (ulong)(row0 + idx) * p.dim + ch;                                \
      out[oidx] = (1.0f - tanh(dfv)) * h[oidx] + tanh(dgv) * m[oidx];               \
    }                                                                               \
  }
  INK2_MG_EMIT(0u, df0, dg0);
  INK2_MG_EMIT(1u, df1, dg1);
  INK2_MG_EMIT(2u, df2, dg2);
  INK2_MG_EMIT(3u, df3, dg3);
  INK2_MG_EMIT(4u, df4, dg4);
  INK2_MG_EMIT(5u, df5, dg5);
  INK2_MG_EMIT(6u, df6, dg6);
  INK2_MG_EMIT(7u, df7, dg7);
#undef INK2_MG_EMIT
}

// Static causal short convolution (modeling_inkling2.py Inkling2ShortConvolution):
// w[c, 0..3] applies to [t-3, t-2, t-1, t]; y = (conv + x) / sqrt(5).
// Reads past rows (< pos0) from `ring` and in-chunk rows from `x`; updates
// `ring` directly when rows == 1 (safe since ring_rows >= 4).
// Thread x: channel; thread y: row.
kernel void ink2_sconv_static(device const float *x [[buffer(0)]],
                              device float *ring [[buffer(1)]],
                              device const float *w [[buffer(2)]],
                              device float *y [[buffer(3)]],
                              constant Ink2SconvParam &p [[buffer(4)]],
                              uint2 i [[thread_position_in_grid]]) {
  uint c = i.x, r = i.y;
  if (c >= p.dim || r >= p.rows) return;
  uint pos = p.pos0 + r;
  device const float *wc = w + (ulong)c * INK2_SCONV_K;
  float xt = x[(ulong)r * p.dim + c];
  float sum = wc[INK2_SCONV_K - 1] * xt;
  for (uint lag = 1; lag < INK2_SCONV_K; lag++) {
    if (pos < lag) continue;
    float v = r >= lag ? x[(ulong)(r - lag) * p.dim + c]
                       : ring[(ulong)((pos - lag) % p.ring_rows) * p.dim + c];
    sum += wc[INK2_SCONV_K - 1 - lag] * v;
  }
  if (p.rows <= p.ring_rows - (INK2_SCONV_K - 1u))
    ring[(ulong)(pos % p.ring_rows) * p.dim + c] = xt;
  float out = (sum + xt) * INK2_SCONV_STATIC_SCALE;
  y[(ulong)r * p.dim + c] = p.round ? bf(out) : out;
}

// Batched multi-state static causal short convolution (one row per state),
// updating each state's ring slot at `pos % ring_rows` in place (safe because
// ring_rows >= 4). Thread x: channel; thread y: row.
kernel void ink2_sconv_static_batched(device const float *x [[buffer(0)]],
                                      device const Ink2SconvTarget *targets [[buffer(1)]],
                                      device const float *w [[buffer(2)]],
                                      device float *y [[buffer(3)]],
                                      constant Ink2SconvParam &p [[buffer(4)]],
                                      uint2 i [[thread_position_in_grid]]) {
  uint c = i.x, r = i.y;
  if (c >= p.dim || r >= p.rows) return;
  device float *ring = targets[r].ring;
  uint pos = targets[r].pos;
  device const float *wc = w + (ulong)c * INK2_SCONV_K;
  float xt = x[(ulong)r * p.dim + c];
  float sum = wc[INK2_SCONV_K - 1] * xt;
  for (uint lag = 1; lag < INK2_SCONV_K; lag++) {
    if (pos < lag) continue;
    sum += wc[INK2_SCONV_K - 1 - lag] *
           ring[(ulong)((pos - lag) % p.ring_rows) * p.dim + c];
  }
  ring[(ulong)(pos % p.ring_rows) * p.dim + c] = xt;
  float out = (sum + xt) * INK2_SCONV_STATIC_SCALE;
  y[(ulong)r * p.dim + c] = p.round ? bf(out) : out;
}

// Dynamic causal short convolution for global layers 5, 11, 17, 23
// (modeling_inkling2.py Inkling2DynamicShortConvolution):
// static_w[lag, c] + dyn_w[row, kv_head, lag] weights x[t - lag, c];
// y = (conv + x) / sqrt(2 * 4 + 1) = (conv + x) / 3. Updates `ring` directly
// when rows == 1. Thread x: channel (0..1023); thread y: row.
kernel void ink2_sconv_dynamic(device const float *x [[buffer(0)]],
                               device float *ring [[buffer(1)]],
                               device const float *static_w [[buffer(2)]],
                               device const float *dyn_w [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               constant Ink2SconvParam &p [[buffer(5)]],
                               uint2 i [[thread_position_in_grid]]) {
  uint c = i.x, r = i.y;
  if (c >= p.dim || r >= p.rows) return;
  uint pos = p.pos0 + r;
  uint kv_h = c / INK2_HEAD_DIM;
  device const float *dw = dyn_w + ((ulong)r * INK2_KV_HEADS + kv_h) * INK2_SCONV_K;
  float xt = x[(ulong)r * p.dim + c];
  float sum = (static_w[c] + dw[0]) * xt;
  for (uint lag = 1; lag < INK2_SCONV_K; lag++) {
    if (pos < lag) continue;
    float v = r >= lag ? x[(ulong)(r - lag) * p.dim + c]
                       : ring[(ulong)((pos - lag) % p.ring_rows) * p.dim + c];
    sum += (static_w[(ulong)lag * p.dim + c] + dw[lag]) * v;
  }
  if (p.rows <= p.ring_rows - (INK2_SCONV_K - 1u))
    ring[(ulong)(pos % p.ring_rows) * p.dim + c] = xt;
  float out = (sum + xt) * INK2_SCONV_DYNAMIC_SCALE;
  y[(ulong)r * p.dim + c] = p.round ? bf(out) : out;
}

// Batched multi-state dynamic causal short convolution (one row per state),
// updating each state's ring slot at `pos % ring_rows` in place.
kernel void ink2_sconv_dynamic_batched(device const float *x [[buffer(0)]],
                                       device const Ink2SconvTarget *targets [[buffer(1)]],
                                       device const float *static_w [[buffer(2)]],
                                       device const float *dyn_w [[buffer(3)]],
                                       device float *y [[buffer(4)]],
                                       constant Ink2SconvParam &p [[buffer(5)]],
                                       uint2 i [[thread_position_in_grid]]) {
  uint c = i.x, r = i.y;
  if (c >= p.dim || r >= p.rows) return;
  device float *ring = targets[r].ring;
  uint pos = targets[r].pos;
  uint kv_h = c / INK2_HEAD_DIM;
  device const float *dw = dyn_w + ((ulong)r * INK2_KV_HEADS + kv_h) * INK2_SCONV_K;
  float xt = x[(ulong)r * p.dim + c];
  float sum = (static_w[c] + dw[0]) * xt;
  for (uint lag = 1; lag < INK2_SCONV_K; lag++) {
    if (pos < lag) continue;
    sum += (static_w[(ulong)lag * p.dim + c] + dw[lag]) *
           ring[(ulong)((pos - lag) % p.ring_rows) * p.dim + c];
  }
  ring[(ulong)(pos % p.ring_rows) * p.dim + c] = xt;
  float out = (sum + xt) * INK2_SCONV_DYNAMIC_SCALE;
  y[(ulong)r * p.dim + c] = p.round ? bf(out) : out;
}

// Static causal short convolution fused with residual addition
// (out = cur + bf((conv + x) / sqrt(5))) or block boundary push
// (out = bf((conv + x) / sqrt(5)) and blk_dst = cur).
// mode == 0: out = cur + sconv; mode == 1: out = sconv and blk_dst = cur.
kernel void ink2_sconv_static_post(device const float *x [[buffer(0)]],
                                   device float *ring [[buffer(1)]],
                                   device const float *w [[buffer(2)]],
                                   device const float *cur [[buffer(3)]],
                                   device float *out [[buffer(4)]],
                                   device float *blk_dst [[buffer(5)]],
                                   constant Ink2SconvParam &p [[buffer(6)]],
                                   uint2 i [[thread_position_in_grid]]) {
  uint c = i.x, r = i.y;
  if (c >= p.dim || r >= p.rows) return;
  uint pos = p.pos0 + r;
  device const float *wc = w + (ulong)c * INK2_SCONV_K;
  ulong idx = (ulong)r * p.dim + c;
  float xt = x[idx];
  float sum = wc[INK2_SCONV_K - 1u] * xt;
  for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
    if (pos < lag) continue;
    float v = r >= lag ? x[(ulong)(r - lag) * p.dim + c]
                       : ring[(ulong)((pos - lag) % p.ring_rows) * p.dim + c];
    sum += wc[INK2_SCONV_K - 1u - lag] * v;
  }
  if (p.rows <= p.ring_rows - (INK2_SCONV_K - 1u))
    ring[(ulong)(pos % p.ring_rows) * p.dim + c] = xt;
  float sc = bf((sum + xt) * INK2_SCONV_STATIC_SCALE);
  if (p.round == 0u) {
    out[idx] = cur[idx] + sc;
  } else {
    out[idx] = sc;
    blk_dst[idx] = cur[idx];
  }
}

// Batched multi-state static causal short convolution fused with post-attention
// residual add (p.round == 0) or block boundary copy (p.round == 1).
kernel void ink2_sconv_static_post_batched(device const float *x [[buffer(0)]],
                                           device const Ink2SconvTarget *targets [[buffer(1)]],
                                           device const float *w [[buffer(2)]],
                                           device const float *cur [[buffer(3)]],
                                           device float *out [[buffer(4)]],
                                           device float *blk_dst [[buffer(5)]],
                                           constant Ink2SconvParam &p [[buffer(6)]],
                                           uint2 i [[thread_position_in_grid]]) {
  uint c = i.x, r = i.y;
  if (c >= p.dim || r >= p.rows) return;
  device float *ring = targets[r].ring;
  uint pos = targets[r].pos;
  device const float *wc = w + (ulong)c * INK2_SCONV_K;
  ulong idx = (ulong)r * p.dim + c;
  float xt = x[idx];
  float sum = wc[INK2_SCONV_K - 1u] * xt;
  for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
    if (pos < lag) continue;
    sum += wc[INK2_SCONV_K - 1u - lag] *
           ring[(ulong)((pos - lag) % p.ring_rows) * p.dim + c];
  }
  ring[(ulong)(pos % p.ring_rows) * p.dim + c] = xt;
  float sc = bf((sum + xt) * INK2_SCONV_STATIC_SCALE);
  if (p.round == 0u) {
    out[idx] = cur[idx] + sc;
  } else {
    out[idx] = sc;
    blk_dst[idx] = cur[idx];
  }
}

// Fused m = 1 static K/V short convolution, Q/K/V/R head prep, and BF16 KV
// cache store for sliding layers.
// Grid: x = 64 heads, y = 1. Threadgroup: 128 threads.
kernel void ink2_sconv_qkvr_prep_m1(device const float *q_in [[buffer(0)]],
                                    device const float *k_raw [[buffer(1)]],
                                    device const float *v_raw [[buffer(2)]],
                                    device const float *r_in [[buffer(3)]],
                                    device float *k_ring [[buffer(4)]],
                                    device const float *k_sconv_w [[buffer(5)]],
                                    device float *v_ring [[buffer(6)]],
                                    device const float *v_sconv_w [[buffer(7)]],
                                    device const float *q_scale [[buffer(8)]],
                                    device const float *r_scale [[buffer(9)]],
                                    device bfloat *q_out [[buffer(10)]],
                                    device bfloat *k_cache [[buffer(11)]],
                                    device bfloat *v_cache [[buffer(12)]],
                                    device float *r_out [[buffer(13)]],
                                    constant Ink2QkvrParam &p [[buffer(14)]],
                                    uint head [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  uint pos = p.pos0;
  uint slot = p.ring_rows ? (pos % p.ring_rows) : pos;

  if (head < INK2_HEADS) {
    uint h = head;
    float v = q_in[h * INK2_HEAD_DIM + t] * q_scale[h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = bf(v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f));
    q_out[(ulong)h * p.q_stride * INK2_HEAD_DIM + t] = bfloat(clipped);
    return;
  }

  if (head < INK2_HEADS + INK2_KV_HEADS) {
    uint h = head - INK2_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    device const float *wc = k_sconv_w + (ulong)c * INK2_SCONV_K;
    float xt = k_raw[c];
    float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
    for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
      if (pos >= lag)
        csum += wc[INK2_SCONV_K - 1u - lag] *
                k_ring[(ulong)((pos - lag) % INK2_SCONV_RING) * INK2_KV_DIM + c];
    }
    k_ring[(ulong)(pos % INK2_SCONV_RING) * INK2_KV_DIM + c] = xt;
    float v = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f);
    k_cache[(ulong)slot * INK2_KV_DIM + c] = bfloat(bf(clipped));
    return;
  }

  if (head < INK2_HEADS + 2u * INK2_KV_HEADS) {
    uint h = head - INK2_HEADS - INK2_KV_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    device const float *wc = v_sconv_w + (ulong)c * INK2_SCONV_K;
    float xt = v_raw[c];
    float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
    for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
      if (pos >= lag)
        csum += wc[INK2_SCONV_K - 1u - lag] *
                v_ring[(ulong)((pos - lag) % INK2_SCONV_RING) * INK2_KV_DIM + c];
    }
    v_ring[(ulong)(pos % INK2_SCONV_RING) * INK2_KV_DIM + c] = xt;
    float v = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
    float inv = rsqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM) / float(INK2_HEAD_DIM) + INK2_RMS_EPS);
    v_cache[(ulong)slot * INK2_KV_DIM + c] = bfloat(bf(v * inv));
    return;
  }

  uint h = head - INK2_HEADS - 2u * INK2_KV_HEADS;
  if (t >= INK2_D_REL) return;
  float v = r_in[h * INK2_D_REL + t] * r_scale[h * INK2_D_REL + t];
  float sq = v * v;
  for (uint off = INK2_D_REL / 2u; off > 0u; off >>= 1u) sq += simd_shuffle_xor(sq, off);
  r_out[h * INK2_D_REL + t] = bf(v * min(INK2_REL_CLIP / (sqrt(sq) + INK2_CLIP_EPS), 1.0f));
}

// Fused m = 1 static K/V short convolution + Q/K/V/R head prep + FP8 KV store
// for sliding layers. Grid: x = 64 heads, y = 1. Threadgroup: 128 threads.
kernel void ink2_sconv_qkvr_prep_fp8_m1(device const float *q_in [[buffer(0)]],
                                        device const float *k_raw [[buffer(1)]],
                                        device const float *v_raw [[buffer(2)]],
                                        device const float *r_in [[buffer(3)]],
                                        device float *k_ring [[buffer(4)]],
                                        device const float *k_sconv_w [[buffer(5)]],
                                        device float *v_ring [[buffer(6)]],
                                        device const float *v_sconv_w [[buffer(7)]],
                                        device const float *q_scale [[buffer(8)]],
                                        device const float *r_scale [[buffer(9)]],
                                        device bfloat *q_out [[buffer(10)]],
                                        device uchar *k_cache [[buffer(11)]],
                                        device uchar *v_cache [[buffer(12)]],
                                        device float *r_out [[buffer(13)]],
                                        constant Ink2QkvrParam &p [[buffer(14)]],
                                        uint head [[threadgroup_position_in_grid]],
                                        uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  uint pos = p.pos0;
  uint slot = p.ring_rows ? (pos % p.ring_rows) : pos;

  if (head < INK2_HEADS) {
    uint h = head;
    float v = q_in[h * INK2_HEAD_DIM + t] * q_scale[h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = bf(v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f));
    q_out[(ulong)h * p.q_stride * INK2_HEAD_DIM + t] = bfloat(clipped);
    return;
  }

  if (head < INK2_HEADS + INK2_KV_HEADS) {
    uint h = head - INK2_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    device const float *wc = k_sconv_w + (ulong)c * INK2_SCONV_K;
    float xt = k_raw[c];
    float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
    for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
      if (pos >= lag)
        csum += wc[INK2_SCONV_K - 1u - lag] *
                k_ring[(ulong)((pos - lag) % INK2_SCONV_RING) * INK2_KV_DIM + c];
    }
    k_ring[(ulong)(pos % INK2_SCONV_RING) * INK2_KV_DIM + c] = xt;
    float v = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f);
    float amax = tg_max(fabs(clipped), tmp, t, INK2_HEAD_DIM);
    half h_s256 = ink2_fp8_head_scale256(amax);
    uchar code = amax > 0.0f ? ink2_fp8_encode(clipped * (INK2_FP8_SCALE / float(h_s256))) : 0u;
    device uchar *dst = k_cache + (ulong)slot * INK2_FP8_KV_ROW_BYTES;
    dst[c] = code;
    if (t == 0u) ((device half *)(dst + INK2_FP8_KV_SCALES_OFF))[h] = h_s256;
    return;
  }

  if (head < INK2_HEADS + 2u * INK2_KV_HEADS) {
    uint h = head - INK2_HEADS - INK2_KV_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    device const float *wc = v_sconv_w + (ulong)c * INK2_SCONV_K;
    float xt = v_raw[c];
    float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
    for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
      if (pos >= lag)
        csum += wc[INK2_SCONV_K - 1u - lag] *
                v_ring[(ulong)((pos - lag) % INK2_SCONV_RING) * INK2_KV_DIM + c];
    }
    v_ring[(ulong)(pos % INK2_SCONV_RING) * INK2_KV_DIM + c] = xt;
    float v = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
    float inv = rsqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM) / float(INK2_HEAD_DIM) + INK2_RMS_EPS);
    float normed = v * inv;
    float amax = tg_max(fabs(normed), tmp, t, INK2_HEAD_DIM);
    half h_s256 = ink2_fp8_head_scale256(amax);
    uchar code = amax > 0.0f ? ink2_fp8_encode(normed * (INK2_FP8_SCALE / float(h_s256))) : 0u;
    device uchar *dst = v_cache + (ulong)slot * INK2_FP8_KV_ROW_BYTES;
    dst[c] = code;
    if (t == 0u) ((device half *)(dst + INK2_FP8_KV_SCALES_OFF))[h] = h_s256;
    return;
  }

  uint h = head - INK2_HEADS - 2u * INK2_KV_HEADS;
  if (t >= INK2_D_REL) return;
  float v = r_in[h * INK2_D_REL + t] * r_scale[h * INK2_D_REL + t];
  float sq = v * v;
  for (uint off = INK2_D_REL / 2u; off > 0u; off >>= 1u) sq += simd_shuffle_xor(sq, off);
  r_out[h * INK2_D_REL + t] = bf(v * min(INK2_REL_CLIP / (sqrt(sq) + INK2_CLIP_EPS), 1.0f));
}

// Writes the last `min(rows, ring_rows)` rows of a contiguous chunk into the
// short-convolution ring buffer after the convolution kernel completes.
kernel void ink2_sconv_ring_save(device const float *x [[buffer(0)]],
                                 device float *ring [[buffer(1)]],
                                 constant Ink2SconvParam &p [[buffer(2)]],
                                 uint2 i [[thread_position_in_grid]]) {
  uint c = i.x;
  uint keep = min(p.rows, p.ring_rows);
  if (c >= p.dim || i.y >= keep) return;
  uint r = p.rows - keep + i.y;
  uint slot = (p.pos0 + r) % p.ring_rows;
  ring[(ulong)slot * p.dim + c] = x[(ulong)r * p.dim + c];
}

// Per-head Q/K/V/R normalization, L2 clipping and optional global log scaling
// (modeling_inkling2.py Inkling2ScaledL2Clip, Inkling2L2Clip, Inkling2LogScale,
// Inkling2UnweightedRMSNorm). Writes BF16 Q into `q_out`, BF16 K and V directly
// into the KV cache, and FP32 (BF16-rounded) R into `r_out`.
// Grid: x = 24 (Q) + 8 (K) + 8 (V) + 24 (R) = 64 heads; y = rows.
// Threadgroup: 128 threads.
kernel void ink2_qkvr_prep(device const float *q_in [[buffer(0)]],
                           device const float *k_in [[buffer(1)]],
                           device const float *v_in [[buffer(2)]],
                           device const float *r_in [[buffer(3)]],
                           device const float *q_scale [[buffer(4)]],
                           device const float *r_scale [[buffer(5)]],
                           device bfloat *q_out [[buffer(6)]],
                           device bfloat *k_cache [[buffer(7)]],
                           device bfloat *v_cache [[buffer(8)]],
                           device float *r_out [[buffer(9)]],
                           device const Ink2KvTarget *targets [[buffer(10)]],
                           constant Ink2QkvrParam &p [[buffer(11)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  uint head = tg.x, row = tg.y;
  if (row >= p.rows) return;
  uint pos = p.batched ? targets[row].pos : p.pos0 + row;
  uint ring_rows = p.batched ? targets[row].ring_rows : p.ring_rows;
  uint slot = ring_rows ? (pos % ring_rows) : pos;
  float tau = p.is_global
                  ? 1.0f + INK2_LOG_ALPHA * log(max(float(pos + 1u) / INK2_LOG_FLOOR, 1.0f))
                  : 1.0f;

  // Query heads 0..23: scaled L2 clip + optional log scale -> head-major BF16.
  if (head < INK2_HEADS) {
    uint h = head;
    float v = q_in[(ulong)row * INK2_Q_DIM + h * INK2_HEAD_DIM + t] *
              q_scale[h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = bf(v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f));
    float final_v = p.is_global ? bf(clipped * tau) : clipped;
    q_out[((ulong)h * p.q_stride + row) * INK2_HEAD_DIM + t] = bfloat(final_v);
    return;
  }

  // Key heads 24..31: unweighted L2 clip -> BF16 KV cache.
  if (head < INK2_HEADS + INK2_KV_HEADS) {
    if (p.skip_kv) return;
    uint h = head - INK2_HEADS;
    float v = k_in[(ulong)row * INK2_KV_DIM + h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f);
    device bfloat *dst;
    uint dst_slot = slot;
    if (p.page_shift) {
      device const ulong *addrs = (device const ulong *)(p.batched ? targets[row].k : k_cache);
      dst = (device bfloat *)(addrs[pos >> p.page_shift] + p.k_slice_off);
      dst_slot = pos & ((1u << p.page_shift) - 1u);
    } else {
      dst = p.batched ? targets[row].k : k_cache;
    }
    dst[(ulong)dst_slot * INK2_KV_DIM + h * INK2_HEAD_DIM + t] = bfloat(bf(clipped));
    return;
  }

  // Value heads 32..39: unweighted RMSNorm -> BF16 KV cache.
  if (head < INK2_HEADS + 2 * INK2_KV_HEADS) {
    if (p.skip_kv) return;
    uint h = head - INK2_HEADS - INK2_KV_HEADS;
    float v = v_in[(ulong)row * INK2_KV_DIM + h * INK2_HEAD_DIM + t];
    float inv = rsqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM) / float(INK2_HEAD_DIM) + INK2_RMS_EPS);
    device bfloat *dst;
    uint dst_slot = slot;
    if (p.page_shift) {
      device const ulong *addrs = (device const ulong *)(p.batched ? targets[row].k : k_cache);
      dst = (device bfloat *)(addrs[pos >> p.page_shift] + p.v_slice_off);
      dst_slot = pos & ((1u << p.page_shift) - 1u);
    } else {
      dst = p.batched ? targets[row].v : v_cache;
    }
    dst[(ulong)dst_slot * INK2_KV_DIM + h * INK2_HEAD_DIM + t] = bfloat(bf(v * inv));
    return;
  }

  // Relative heads 40..63 (16 dims each): scaled L2 clip + optional log scale.
  uint h = head - INK2_HEADS - 2 * INK2_KV_HEADS;
  if (t >= INK2_D_REL) return;
  float v = r_in[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] *
            r_scale[h * INK2_D_REL + t];
  float sq = v * v;
  // Reduce across the first 16 lanes of simdgroup 0.
  for (uint off = INK2_D_REL / 2; off > 0; off >>= 1) sq += simd_shuffle_xor(sq, off);
  float clipped = bf(v * min(INK2_REL_CLIP / (sqrt(sq) + INK2_CLIP_EPS), 1.0f));
  float final_v = p.is_global ? bf(clipped * tau) : clipped;
  r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] = final_v;
}

// Per-head Q/K/V/R normalization, L2 clipping and optional global log scaling
// storing K and V as packed FP8 E4M3 rows with per-head FP16 scales.
// Grid: x = 24 (Q) + 8 (K) + 8 (V) + 24 (R) = 64 heads; y = rows.
// Threadgroup: 128 threads.
kernel void ink2_qkvr_prep_fp8(device const float *q_in [[buffer(0)]],
                               device const float *k_in [[buffer(1)]],
                               device const float *v_in [[buffer(2)]],
                               device const float *r_in [[buffer(3)]],
                               device const float *q_scale [[buffer(4)]],
                               device const float *r_scale [[buffer(5)]],
                               device bfloat *q_out [[buffer(6)]],
                               device uchar *k_cache [[buffer(7)]],
                               device uchar *v_cache [[buffer(8)]],
                               device float *r_out [[buffer(9)]],
                               device const Ink2KvTarget *targets [[buffer(10)]],
                               constant Ink2QkvrParam &p [[buffer(11)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  uint head = tg.x, row = tg.y;
  if (row >= p.rows) return;
  uint pos = p.batched ? targets[row].pos : p.pos0 + row;
  uint ring_rows = p.batched ? targets[row].ring_rows : p.ring_rows;
  uint slot = ring_rows ? (pos % ring_rows) : pos;
  float tau = p.is_global
                  ? 1.0f + INK2_LOG_ALPHA * log(max(float(pos + 1u) / INK2_LOG_FLOOR, 1.0f))
                  : 1.0f;

  // Query heads 0..23: scaled L2 clip + optional log scale -> head-major BF16.
  if (head < INK2_HEADS) {
    uint h = head;
    float v = q_in[(ulong)row * INK2_Q_DIM + h * INK2_HEAD_DIM + t] *
              q_scale[h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = bf(v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f));
    float final_v = p.is_global ? bf(clipped * tau) : clipped;
    q_out[((ulong)h * p.q_stride + row) * INK2_HEAD_DIM + t] = bfloat(final_v);
    return;
  }

  // Key heads 24..31: unweighted L2 clip -> packed FP8 E4M3 KV cache.
  if (head < INK2_HEADS + INK2_KV_HEADS) {
    if (p.skip_kv) return;
    uint h = head - INK2_HEADS;
    float v = k_in[(ulong)row * INK2_KV_DIM + h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f);
    float amax = tg_max(fabs(clipped), tmp, t, INK2_HEAD_DIM);
    half h_s256 = ink2_fp8_head_scale256(amax);
    uchar code = amax > 0.0f ? ink2_fp8_encode(clipped * (INK2_FP8_SCALE / float(h_s256))) : 0u;
    device uchar *dst;
    if (p.page_shift) {
      device const ulong *addrs = (device const ulong *)(p.batched ? (device const uchar *)targets[row].k : k_cache);
      uint dst_slot = pos & ((1u << p.page_shift) - 1u);
      dst = (device uchar *)(addrs[pos >> p.page_shift] + p.k_slice_off) +
            (ulong)dst_slot * INK2_FP8_KV_ROW_BYTES;
    } else {
      dst = (p.batched ? (device uchar *)targets[row].k : k_cache) +
            (ulong)slot * INK2_FP8_KV_ROW_BYTES;
    }
    dst[h * INK2_HEAD_DIM + t] = code;
    if (t == 0u) ((device half *)(dst + INK2_FP8_KV_SCALES_OFF))[h] = h_s256;
    return;
  }

  // Value heads 32..39: unweighted RMSNorm -> packed FP8 E4M3 KV cache.
  if (head < INK2_HEADS + 2 * INK2_KV_HEADS) {
    if (p.skip_kv) return;
    uint h = head - INK2_HEADS - INK2_KV_HEADS;
    float v = v_in[(ulong)row * INK2_KV_DIM + h * INK2_HEAD_DIM + t];
    float inv = rsqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM) / float(INK2_HEAD_DIM) + INK2_RMS_EPS);
    float normed = v * inv;
    float amax = tg_max(fabs(normed), tmp, t, INK2_HEAD_DIM);
    half h_s256 = ink2_fp8_head_scale256(amax);
    uchar code = amax > 0.0f ? ink2_fp8_encode(normed * (INK2_FP8_SCALE / float(h_s256))) : 0u;
    device uchar *dst;
    if (p.page_shift) {
      device const ulong *addrs = (device const ulong *)(p.batched ? (device const uchar *)targets[row].k : k_cache);
      uint dst_slot = pos & ((1u << p.page_shift) - 1u);
      dst = (device uchar *)(addrs[pos >> p.page_shift] + p.v_slice_off) +
            (ulong)dst_slot * INK2_FP8_KV_ROW_BYTES;
    } else {
      dst = (p.batched ? (device uchar *)targets[row].v : v_cache) +
            (ulong)slot * INK2_FP8_KV_ROW_BYTES;
    }
    dst[h * INK2_HEAD_DIM + t] = code;
    if (t == 0u) ((device half *)(dst + INK2_FP8_KV_SCALES_OFF))[h] = h_s256;
    return;
  }

  // Relative heads 40..63 (16 dims each): scaled L2 clip + optional log scale.
  uint h = head - INK2_HEADS - 2 * INK2_KV_HEADS;
  if (t >= INK2_D_REL) return;
  float v = r_in[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] *
            r_scale[h * INK2_D_REL + t];
  float sq = v * v;
  for (uint off = INK2_D_REL / 2; off > 0; off >>= 1) sq += simd_shuffle_xor(sq, off);
  float clipped = bf(v * min(INK2_REL_CLIP / (sqrt(sq) + INK2_CLIP_EPS), 1.0f));
  float final_v = p.is_global ? bf(clipped * tau) : clipped;
  r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] = final_v;
}

// Floats per (row, head, partition) in FlashDecoding partials: m, l, acc[128].
constant constexpr uint INK2_PART_FLOATS = INK2_HEAD_DIM + 2;

// Phase 2 of FlashDecoding attention: merges partitions, adds per-token sink
// logit to the softmax denominator, multiplies by sigmoid(gate), and rounds to
// BF16. Grid: x = heads (24), y = rows. Threadgroup: 32 threads (4 dims each).
kernel void ink2_attend_combine(device const float *part [[buffer(0)]],
                                device const float *sink [[buffer(1)]],
                                device const float *gate [[buffer(2)]],
                                device float *out [[buffer(3)]],
                                constant Ink2AttendDecodeParam &p [[buffer(4)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
  uint h = tg.x, row = tg.y;
  if (h >= INK2_HEADS || row >= p.rows) return;
  device const float *base =
      part + ((ulong)row * INK2_HEADS + h) * p.part_stride * INK2_PART_FLOATS;
  float sink_v = sink[(ulong)row * INK2_HEADS + h];
  float m_all = sink_v;
  for (uint k = 0; k < p.nparts; k++) {
    float mk = base[(ulong)k * INK2_PART_FLOATS];
    m_all = max(m_all, mk);
  }
  float l_all = exp(sink_v - m_all);
  float4 o_all = float4(0.0f);
  for (uint k = 0; k < p.nparts; k++) {
    device const float *pk = base + (ulong)k * INK2_PART_FLOATS;
    float mk = pk[0];
    if (mk == -INFINITY) continue;
    float w = exp(mk - m_all);
    l_all += pk[1] * w;
    o_all += ((device const float4 *)(pk + 2))[lane] * w;
  }
  float inv_l = 1.0f / l_all;
  ulong off = (ulong)row * INK2_Q_DIM + h * INK2_HEAD_DIM + lane * INK2_DECODE_VEC4;
  float4 gv = *(device const float4 *)(gate + off);
  float4 res;
  for (uint c = 0; c < INK2_DECODE_VEC4; c++)
    res[c] = bf(bf(o_all[c] * inv_l) * sigm(gv[c]));
  *(device float4 *)(out + off) = res;
}

// Unpacks a contiguous slice of packed FP8 E4M3 K and V rows into BF16 slab
// buffers once per attention pass so FlashAttention prefill reads BF16 directly
// from SLC/L2 cache with 16 KiB threadgroup memory.
// Grid: x = n_rows, y = 1, z = 1. Threadgroup: 256 threads (8 simdgroups = 8 KV
// heads, 32 lanes = 4 dims each).
kernel void ink2_fp8_dequant_kv(device const uchar *k_src [[buffer(0)]],
                                device const uchar *v_src [[buffer(1)]],
                                device bfloat *k_dst [[buffer(2)]],
                                device bfloat *v_dst [[buffer(3)]],
                                constant Ink2Fp8DequantParam &p [[buffer(4)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.n_rows) return;
  uint pos = p.start_row + row;
  device const uchar *kr;
  device const uchar *vr;
  if (p.page_shift) {
    ulong page_base = ((device const ulong *)k_src)[pos >> p.page_shift];
    ulong row_off = ulong(pos & ((1u << p.page_shift) - 1u)) * INK2_FP8_KV_ROW_BYTES;
    kr = (device const uchar *)(page_base + p.k_slice_off) + row_off;
    vr = (device const uchar *)(page_base + p.v_slice_off) + row_off;
  } else {
    ulong src_off = ulong(pos) * INK2_FP8_KV_ROW_BYTES;
    kr = k_src + src_off;
    vr = v_src + src_off;
  }
  float ksc = float(((device const half *)(kr + INK2_FP8_KV_SCALES_OFF))[sg]);
  float vsc = float(((device const half *)(vr + INK2_FP8_KV_SCALES_OFF))[sg]);
  uint kp = ((device const uint *)(kr + sg * INK2_HEAD_DIM))[lane];
  uint vp = ((device const uint *)(vr + sg * INK2_HEAD_DIM))[lane];
  ulong dst_off = ulong(row) * INK2_KV_DIM + sg * INK2_HEAD_DIM;
  ((device bfloat4 *)(k_dst + dst_off))[lane] = bfloat4(fp8x4(kp) * ksc);
  ((device bfloat4 *)(v_dst + dst_off))[lane] = bfloat4(fp8x4(vp) * vsc);
}

// Phase 1 of FlashDecoding attention with on-the-fly relative position bias
// from r_out ([rows, 24, 16] FP32) and transposed rel_proj_t ([1024, 16] BF16).
kernel void ink2_attend_part_rel(device const bfloat *q [[buffer(0)]],
                                 device const bfloat *k_cache [[buffer(1)]],
                                 device const bfloat *v_cache [[buffer(2)]],
                                 device const float *r_out [[buffer(3)]],
                                 device const ushort *rel_proj_t [[buffer(4)]],
                                 device const Ink2KvTarget *targets [[buffer(5)]],
                                 device float *part [[buffer(6)]],
                                 constant Ink2AttendDecodeParam &p [[buffer(7)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_m[INK2_GQA][INK2_DECODE_SGS];
  threadgroup float sg_l[INK2_GQA][INK2_DECODE_SGS];
  threadgroup float4 sg_o[INK2_GQA][INK2_DECODE_SGS][INK2_SIMD];

  uint kv_h = tg.x, part_idx = tg.y, row = tg.z;
  if (row >= p.rows || kv_h >= INK2_KV_HEADS || part_idx >= p.nparts) return;

  uint q_pos = p.batched ? targets[row].pos : p.pos0 + row;
  uint ring_rows = p.batched ? targets[row].ring_rows : p.ring_rows;
  device const bfloat *k_base = p.batched ? targets[row].k : k_cache;
  device const bfloat *v_base = p.batched ? targets[row].v : v_cache;

  uint kv_lo = (p.window && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
  uint kv_hi = q_pos + 1u;
  uint total_k = kv_hi - kv_lo;
  uint per_part = (total_k + p.nparts - 1u) / p.nparts;
  uint k_start = kv_lo + part_idx * per_part;
  uint k_end = min(kv_hi, k_start + per_part);
  if (k_start >= k_end) {
    if (sg < INK2_GQA) {
      uint h = kv_h * INK2_GQA + sg;
      device float *dst =
          part + (((ulong)row * INK2_HEADS + h) * p.part_stride + part_idx) * INK2_PART_FLOATS;
      if (lane == 0u) dst[0] = -INFINITY, dst[1] = 0.0f;
      ((device float4 *)(dst + 2))[lane] = float4(0.0f);
    }
    return;
  }

  float scale_log2 = rsqrt(float(INK2_HEAD_DIM)) * M_LOG2E_F;
  float4 qv[INK2_GQA];
  float r_rel[INK2_GQA] = {0.0f, 0.0f, 0.0f};
  for (uint g = 0u; g < INK2_GQA; g++) {
    uint h = kv_h * INK2_GQA + g;
    device const bfloat4 *qp =
        (device const bfloat4 *)(q + ((ulong)h * p.q_stride + row) * INK2_HEAD_DIM);
    qv[g] = float4(qp[lane]) * scale_log2;
    if (lane < INK2_D_REL)
      r_rel[g] = r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + lane] * M_LOG2E_F;
  }

  float m_run[INK2_GQA] = {-INFINITY, -INFINITY, -INFINITY};
  float l_run[INK2_GQA] = {0.0f, 0.0f, 0.0f};
  float4 o_run[INK2_GQA] = {float4(0.0f), float4(0.0f), float4(0.0f)};

  device const ulong *page_addrs = p.page_shift ? (device const ulong *)k_base : nullptr;
  uint page_mask = p.page_shift ? ((1u << p.page_shift) - 1u) : 0u;
  uint cached_page = 0xFFFFFFFFu;
  ulong cached_page_base = 0u;
  bool no_rel = (q_pos >= (k_end - 1u) + INK2_REL_EXTENT);

  for (uint j = k_start + sg; j < k_end; j += INK2_DECODE_SGS) {
    device const bfloat *k_row;
    device const bfloat *v_row;
    if (p.page_shift) {
      uint p_idx = j >> p.page_shift;
      if (p_idx != cached_page) {
        cached_page = p_idx;
        cached_page_base = page_addrs[p_idx];
      }
      ulong kv_off = (ulong)(j & page_mask) * INK2_KV_DIM + kv_h * INK2_HEAD_DIM;
      k_row = (device const bfloat *)(cached_page_base + p.k_slice_off) + kv_off;
      v_row = (device const bfloat *)(cached_page_base + p.v_slice_off) + kv_off;
    } else {
      uint slot = ring_rows ? (j % ring_rows) : j;
      ulong kv_off = (ulong)slot * INK2_KV_DIM + kv_h * INK2_HEAD_DIM;
      k_row = k_base + kv_off;
      v_row = v_base + kv_off;
    }
    float4 kv = float4(((device const bfloat4 *)k_row)[lane]);
    float4 vv = float4(((device const bfloat4 *)v_row)[lane]);
    if (no_rel) {
#pragma unroll
      for (uint g = 0u; g < INK2_GQA; g++) {
        float s = simd_sum(dot(qv[g], kv));
        float mn = max(m_run[g], s);
        float a = m_run[g] == -INFINITY ? 0.0f : exp2(m_run[g] - mn);
        float b = exp2(s - mn);
        o_run[g] = o_run[g] * a + vv * b;
        l_run[g] = l_run[g] * a + b;
        m_run[g] = mn;
      }
    } else {
      uint dist = q_pos - j;
      float pw = (dist < INK2_REL_EXTENT && lane < INK2_D_REL)
                     ? bf16f(rel_proj_t[(ulong)dist * INK2_D_REL + lane])
                     : 0.0f;
#pragma unroll
      for (uint g = 0u; g < INK2_GQA; g++) {
        float s = simd_sum(dot(qv[g], kv) + r_rel[g] * pw);
        float mn = max(m_run[g], s);
        float a = m_run[g] == -INFINITY ? 0.0f : exp2(m_run[g] - mn);
        float b = exp2(s - mn);
        o_run[g] = o_run[g] * a + vv * b;
        l_run[g] = l_run[g] * a + b;
        m_run[g] = mn;
      }
    }
  }

  for (uint g = 0u; g < INK2_GQA; g++) {
    if (lane == 0u) sg_m[g][sg] = m_run[g], sg_l[g][sg] = l_run[g];
    sg_o[g][sg][lane] = o_run[g];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < INK2_GQA) {
    uint g = sg, h = kv_h * INK2_GQA + g;
    float m_all = max(max(sg_m[g][0], sg_m[g][1]), max(sg_m[g][2], sg_m[g][3]));
    float l_all = 0.0f;
    float4 o_all = float4(0.0f);
    if (m_all > -INFINITY) {
      for (uint s = 0u; s < INK2_DECODE_SGS; s++) {
        if (sg_m[g][s] == -INFINITY) continue;
        float w = exp2(sg_m[g][s] - m_all);
        l_all += sg_l[g][s] * w;
        o_all += sg_o[g][s][lane] * w;
      }
    }
    device float *dst =
        part + (((ulong)row * INK2_HEADS + h) * p.part_stride + part_idx) * INK2_PART_FLOATS;
    if (lane == 0u) dst[0] = (m_all > -INFINITY) ? (m_all * M_LN2_F) : -INFINITY, dst[1] = l_all;
    ((device float4 *)(dst + 2))[lane] = o_all;
  }
}

// Phase 1 of FP8 FlashDecoding attention with on-the-fly relative position bias.
kernel void ink2_attend_part_fp8_rel(device const bfloat *q [[buffer(0)]],
                                     device const uchar *k_cache [[buffer(1)]],
                                     device const uchar *v_cache [[buffer(2)]],
                                     device const float *r_out [[buffer(3)]],
                                     device const ushort *rel_proj_t [[buffer(4)]],
                                     device const Ink2KvTarget *targets [[buffer(5)]],
                                     device float *part [[buffer(6)]],
                                     constant Ink2AttendDecodeParam &p [[buffer(7)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_m[INK2_GQA][INK2_DECODE_SGS];
  threadgroup float sg_l[INK2_GQA][INK2_DECODE_SGS];
  threadgroup float4 sg_o[INK2_GQA][INK2_DECODE_SGS][INK2_SIMD];

  uint kv_h = tg.x, part_idx = tg.y, row = tg.z;
  if (row >= p.rows || kv_h >= INK2_KV_HEADS || part_idx >= p.nparts) return;

  uint q_pos = p.batched ? targets[row].pos : p.pos0 + row;
  uint ring_rows = p.batched ? targets[row].ring_rows : p.ring_rows;
  device const uchar *k_base = p.batched ? (device const uchar *)targets[row].k : k_cache;
  device const uchar *v_base = p.batched ? (device const uchar *)targets[row].v : v_cache;

  uint kv_lo = (p.window && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
  uint kv_hi = q_pos + 1u;
  uint total_k = kv_hi - kv_lo;
  uint per_part = (total_k + p.nparts - 1u) / p.nparts;
  uint k_start = kv_lo + part_idx * per_part;
  uint k_end = min(kv_hi, k_start + per_part);
  if (k_start >= k_end) {
    if (sg < INK2_GQA) {
      uint h = kv_h * INK2_GQA + sg;
      device float *dst =
          part + (((ulong)row * INK2_HEADS + h) * p.part_stride + part_idx) * INK2_PART_FLOATS;
      if (lane == 0u) dst[0] = -INFINITY, dst[1] = 0.0f;
      ((device float4 *)(dst + 2))[lane] = float4(0.0f);
    }
    return;
  }

  float scale_log2 = rsqrt(float(INK2_HEAD_DIM)) * M_LOG2E_F;
  float4 qv[INK2_GQA];
  float r_rel[INK2_GQA] = {0.0f, 0.0f, 0.0f};
  for (uint g = 0u; g < INK2_GQA; g++) {
    uint h = kv_h * INK2_GQA + g;
    device const bfloat4 *qp =
        (device const bfloat4 *)(q + ((ulong)h * p.q_stride + row) * INK2_HEAD_DIM);
    qv[g] = float4(qp[lane]) * scale_log2;
    if (lane < INK2_D_REL)
      r_rel[g] = r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + lane] * M_LOG2E_F;
  }

  float m_run[INK2_GQA] = {-INFINITY, -INFINITY, -INFINITY};
  float l_run[INK2_GQA] = {0.0f, 0.0f, 0.0f};
  float4 o_run[INK2_GQA] = {float4(0.0f), float4(0.0f), float4(0.0f)};

  device const ulong *page_addrs = p.page_shift ? (device const ulong *)k_base : nullptr;
  uint page_mask = p.page_shift ? ((1u << p.page_shift) - 1u) : 0u;
  uint cached_page = 0xFFFFFFFFu;
  ulong cached_page_base = 0u;
  bool no_rel = (q_pos >= (k_end - 1u) + INK2_REL_EXTENT);

  for (uint j = k_start + sg; j < k_end; j += INK2_DECODE_SGS) {
    device const uchar *krow;
    device const uchar *vrow;
    if (p.page_shift) {
      uint p_idx = j >> p.page_shift;
      if (p_idx != cached_page) {
        cached_page = p_idx;
        cached_page_base = page_addrs[p_idx];
      }
      ulong row_off = (ulong)(j & page_mask) * INK2_FP8_KV_ROW_BYTES;
      krow = (device const uchar *)(cached_page_base + p.k_slice_off) + row_off;
      vrow = (device const uchar *)(cached_page_base + p.v_slice_off) + row_off;
    } else {
      uint slot = ring_rows ? (j % ring_rows) : j;
      ulong row_off = (ulong)slot * INK2_FP8_KV_ROW_BYTES;
      krow = k_base + row_off;
      vrow = v_base + row_off;
    }
    float ksc = float(((device const half *)(krow + INK2_FP8_KV_SCALES_OFF))[kv_h]);
    float vsc = float(((device const half *)(vrow + INK2_FP8_KV_SCALES_OFF))[kv_h]);
    float4 kv = fp8x4(((device const uint *)(krow + kv_h * INK2_HEAD_DIM))[lane]);
    float4 vv = fp8x4(((device const uint *)(vrow + kv_h * INK2_HEAD_DIM))[lane]);
    if (no_rel) {
#pragma unroll
      for (uint g = 0u; g < INK2_GQA; g++) {
        float s = simd_sum(dot(qv[g], kv) * ksc);
        float mn = max(m_run[g], s);
        float a = m_run[g] == -INFINITY ? 0.0f : exp2(m_run[g] - mn);
        float b = exp2(s - mn);
        o_run[g] = o_run[g] * a + vv * (b * vsc);
        l_run[g] = l_run[g] * a + b;
        m_run[g] = mn;
      }
    } else {
      uint dist = q_pos - j;
      float pw = (dist < INK2_REL_EXTENT && lane < INK2_D_REL)
                     ? bf16f(rel_proj_t[(ulong)dist * INK2_D_REL + lane])
                     : 0.0f;
#pragma unroll
      for (uint g = 0u; g < INK2_GQA; g++) {
        float s = simd_sum(dot(qv[g], kv) * ksc + r_rel[g] * pw);
        float mn = max(m_run[g], s);
        float a = m_run[g] == -INFINITY ? 0.0f : exp2(m_run[g] - mn);
        float b = exp2(s - mn);
        o_run[g] = o_run[g] * a + vv * (b * vsc);
        l_run[g] = l_run[g] * a + b;
        m_run[g] = mn;
      }
    }
  }

  for (uint g = 0u; g < INK2_GQA; g++) {
    if (lane == 0u) sg_m[g][sg] = m_run[g], sg_l[g][sg] = l_run[g];
    sg_o[g][sg][lane] = o_run[g];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < INK2_GQA) {
    uint g = sg, h = kv_h * INK2_GQA + g;
    float m_all = max(max(sg_m[g][0], sg_m[g][1]), max(sg_m[g][2], sg_m[g][3]));
    float l_all = 0.0f;
    float4 o_all = float4(0.0f);
    if (m_all > -INFINITY) {
      for (uint s = 0u; s < INK2_DECODE_SGS; s++) {
        if (sg_m[g][s] == -INFINITY) continue;
        float w = exp2(sg_m[g][s] - m_all);
        l_all += sg_l[g][s] * w;
        o_all += sg_o[g][s][lane] * w;
      }
    }
    device float *dst =
        part + (((ulong)row * INK2_HEADS + h) * p.part_stride + part_idx) * INK2_PART_FLOATS;
    if (lane == 0u) dst[0] = (m_all > -INFINITY) ? (m_all * M_LN2_F) : -INFINITY, dst[1] = l_all;
    ((device float4 *)(dst + 2))[lane] = o_all;
  }
}

// Tiled MPP FlashAttention prefill with on-the-fly relative position bias
// from r_out ([rows, 24, 16] FP32) and rel_proj_t ([1024, 16] BF16).
kernel void ink2_attend_prefill_rel(device const bfloat *q [[buffer(0)]],
                                    device const bfloat *k_cache [[buffer(1)]],
                                    device const bfloat *v_cache [[buffer(2)]],
                                    device const float *r_out [[buffer(3)]],
                                    device const ushort *rel_proj_t [[buffer(4)]],
                                    device const float *sink [[buffer(5)]],
                                    device const float *gate [[buffer(6)]],
                                    device float *out [[buffer(7)]],
                                    constant Ink2AttendPrefillParam &p [[buffer(8)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BQ = FLASH_ATTN_64_TILE, BK = FLASH_ATTN_64_TILE;
  threadgroup FlashAttn64Smem<bfloat> smem;

  uint q_tiles = (p.rows + BQ - 1u) / BQ;
  uint h = tg / q_tiles, kv_h = h / INK2_GQA;
  uint q0 = (tg % q_tiles) * BQ;
  if (q0 >= p.rows) return;
  bool full_q = q0 + BQ <= p.rows;

  uint first_pos = p.pos0 + q0;
  uint last_row = min(q0 + BQ, p.rows) - 1u;
  uint last_pos = p.pos0 + last_row;
  uint k_lo = (p.window && first_pos + 1u > p.window) ? (first_pos + 1u - p.window) : 0u;
  uint k_hi = last_pos + 1u;
  const float scale_log2 = rsqrt(float(INK2_HEAD_DIM)) * M_LOG2E_F;

  constexpr auto sdesc = matmul2d_descriptor(
      BQ, BK, INK2_HEAD_DIM, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto odesc = matmul2d_descriptor(
      BQ, INK2_HEAD_DIM, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<sdesc, execution_simdgroups<FLASH_ATTN_64_SGROUPS>> sop;
  matmul2d<odesc, execution_simdgroups<FLASH_ATTN_64_SGROUPS>> oop;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
      (device bfloat *)q + (ulong)h * p.q_stride * INK2_HEAD_DIM,
      dextents<int32_t, 2>(INK2_HEAD_DIM, p.rows));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device bfloat *)v_cache, dextents<int32_t, 2>(INK2_KV_DIM, p.ring_rows ? p.ring_rows : k_hi));
  tensor<threadgroup bfloat, extents<int32_t, BK, BQ>, tensor_inline> tp(
      smem.st.probs, extents<int32_t, BK, BQ>());

  auto qt = tq.slice(0, q0);
  auto vt0 = tv_init.slice(kv_h * INK2_HEAD_DIM, 0);
  auto acc = oop.get_destination_cooperative_tensor<decltype(tp), decltype(vt0), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); i++)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;

  float rmax = -INFINITY, rsum = 0.0f;
  device const ulong *page_addrs = p.page_shift ? (device const ulong *)k_cache : nullptr;
  uint page_rows = p.page_shift ? (1u << p.page_shift) : 0u;
  uint page_mask = p.page_shift ? (page_rows - 1u) : 0u;
  for (uint k0 = k_lo; k0 < k_hi;) {
    uint slot0;
    uint chunk = min(BK, k_hi - k0);
    device bfloat *k_ptr;
    device bfloat *v_ptr;
    if (p.page_shift) {
      ulong page_base = page_addrs[k0 >> p.page_shift];
      slot0 = k0 & page_mask;
      chunk = min(chunk, page_rows - slot0);
      k_ptr = (device bfloat *)(page_base + p.k_slice_off);
      v_ptr = (device bfloat *)(page_base + p.v_slice_off);
    } else {
      slot0 = p.ring_rows ? (k0 % p.ring_rows) : k0;
      if (p.ring_rows) chunk = min(chunk, p.ring_rows - slot0);
      k_ptr = (device bfloat *)k_cache;
      v_ptr = (device bfloat *)v_cache;
    }
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk(
        k_ptr, dextents<int32_t, 2>(INK2_KV_DIM, slot0 + chunk));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv(
        v_ptr, dextents<int32_t, 2>(INK2_KV_DIM, slot0 + chunk));
    auto kt = tk.slice(kv_h * INK2_HEAD_DIM, slot0);
    auto vt = tv.slice(kv_h * INK2_HEAD_DIM, slot0);
    auto sc = sop.get_destination_cooperative_tensor<decltype(qt), decltype(kt), float>();
    sop.run(qt, kt, sc);

    bool all_visible = full_q && (chunk == BK) && (k0 + BK - 1u <= first_pos) &&
                       (!p.window || k0 + p.window > last_pos);
    bool no_rel = all_visible && (first_pos >= k0 + BK - 1u + INK2_REL_EXTENT);
    if (no_rel) {
      for (uint16_t i = 0; i < sc.get_capacity(); i++)
        if (sc.is_valid_element(i)) {
          auto at = sc.get_multidimensional_index(i);
          smem.scores[at[1] * BK + at[0]] = sc[i] * scale_log2;
        }
    } else if (all_visible) {
      uint cached_qr = 0xFFFFFFFFu;
      float4 r0 = 0, r1 = 0, r2 = 0, r3 = 0;
      for (uint16_t i = 0; i < sc.get_capacity(); i++)
        if (sc.is_valid_element(i)) {
          auto at = sc.get_multidimensional_index(i);
          uint kr = at[0], qr = at[1];
          uint q_local = q0 + qr;
          uint dist = (p.pos0 + q_local) - (k0 + kr);
          float val = sc[i] * scale_log2;
          if (dist < INK2_REL_EXTENT) {
            if (qr != cached_qr) {
              cached_qr = qr;
              device const float4 *rp =
                  (device const float4 *)(r_out + ((ulong)q_local * INK2_HEADS + h) * INK2_D_REL);
              r0 = rp[0] * M_LOG2E_F;
              r1 = rp[1] * M_LOG2E_F;
              r2 = rp[2] * M_LOG2E_F;
              r3 = rp[3] * M_LOG2E_F;
            }
            device const uint4 *pt = (device const uint4 *)(rel_proj_t + (ulong)dist * INK2_D_REL);
            uint4 q0p = pt[0], q1p = pt[1];
            val += dot(r0, bf16x4(q0p.xy)) + dot(r1, bf16x4(q0p.zw)) +
                   dot(r2, bf16x4(q1p.xy)) + dot(r3, bf16x4(q1p.zw));
          }
          smem.scores[qr * BK + kr] = val;
        }
    } else {
      uint cached_qr = 0xFFFFFFFFu;
      float4 r0 = 0, r1 = 0, r2 = 0, r3 = 0;
      for (uint16_t i = 0; i < sc.get_capacity(); i++)
        if (sc.is_valid_element(i)) {
          auto at = sc.get_multidimensional_index(i);
          uint kr = at[0], qr = at[1];
          uint q_local = q0 + qr;
          float val = -INFINITY;
          if (q_local < p.rows && kr < chunk) {
            uint qpos = p.pos0 + q_local, kpos = k0 + kr;
            if (kpos <= qpos && (!p.window || kpos + p.window > qpos)) {
              val = sc[i] * scale_log2;
              uint dist = qpos - kpos;
              if (dist < INK2_REL_EXTENT) {
                if (qr != cached_qr) {
                  cached_qr = qr;
                  device const float4 *rp =
                      (device const float4 *)(r_out + ((ulong)q_local * INK2_HEADS + h) * INK2_D_REL);
                  r0 = rp[0] * M_LOG2E_F;
                  r1 = rp[1] * M_LOG2E_F;
                  r2 = rp[2] * M_LOG2E_F;
                  r3 = rp[3] * M_LOG2E_F;
                }
                device const uint4 *pt =
                    (device const uint4 *)(rel_proj_t + (ulong)dist * INK2_D_REL);
                uint4 q0p = pt[0], q1p = pt[1];
                val += dot(r0, bf16x4(q0p.xy)) + dot(r1, bf16x4(q0p.zw)) +
                       dot(r2, bf16x4(q1p.xy)) + dot(r3, bf16x4(q1p.zw));
              }
            }
          }
          smem.scores[qr * BK + kr] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (flash_attn_64x64_softmax(smem, sg, lane, !all_visible, rmax, rsum)) {
      for (uint16_t i = 0; i < acc.get_capacity(); i++)
        if (acc.is_valid_element(i))
          acc[i] *= smem.st.row_scale[acc.get_multidimensional_index(i)[1]];
    }
    oop.run(tp, vt, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    k0 += chunk;
  }

  uint row = sg * FLASH_ATTN_64_ROWS_PER_SG + (lane >> 1u);
  if ((lane & 1u) == 0u) {
    uint q_local = q0 + row;
    if (q_local < p.rows) {
      float sv = sink[(ulong)q_local * INK2_HEADS + h] * M_LOG2E_F;
      float fm = max(rmax, sv);
      float oscale = rmax == -INFINITY ? 0.0f : exp2(rmax - fm);
      float fl = rsum * oscale + exp2(sv - fm);
      smem.st.row_aux[row] = oscale;
      smem.st.row_scale[row] = fl;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint16_t i = 0; i < acc.get_capacity(); i++)
    if (acc.is_valid_element(i)) {
      auto at = acc.get_multidimensional_index(i);
      uint q_local = q0 + at[1];
      if (q_local < p.rows) {
        float val = bf(acc[i] * smem.st.row_aux[at[1]] / smem.st.row_scale[at[1]]);
        ulong off = (ulong)q_local * INK2_Q_DIM + h * INK2_HEAD_DIM + at[0];
        out[off] = bf(val * sigm(gate[off]));
      }
    }
}

// Multi-slab global MPP FlashAttention prefill with on-the-fly relative bias.
kernel void ink2_attend_prefill_slab_rel(device const bfloat *q [[buffer(0)]],
                                         device const bfloat *k_slab [[buffer(1)]],
                                         device const bfloat *v_slab [[buffer(2)]],
                                         device const float *r_out [[buffer(3)]],
                                         device const ushort *rel_proj_t [[buffer(4)]],
                                         device const float *sink [[buffer(5)]],
                                         device const float *gate [[buffer(6)]],
                                         device float *out [[buffer(7)]],
                                         device float *slab_ml [[buffer(8)]],
                                         constant Ink2AttendSlabParam &p [[buffer(9)]],
                                         uint tg [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BQ = FLASH_ATTN_64_TILE, BK = FLASH_ATTN_64_TILE;
  threadgroup FlashAttn64Smem<bfloat> smem;

  uint q_tiles = (p.rows + BQ - 1u) / BQ;
  uint h = tg / q_tiles, kv_h = h / INK2_GQA;
  uint q0 = (tg % q_tiles) * BQ;
  if (q0 >= p.rows) return;
  bool full_q = q0 + BQ <= p.rows;

  uint first_pos = p.pos0 + q0;
  uint last_row = min(q0 + BQ, p.rows) - 1u;
  uint last_pos = p.pos0 + last_row;
  uint k_lo = p.k_start;
  uint k_hi = min(p.k_start + p.k_count, last_pos + 1u);
  if (k_hi <= k_lo && !p.is_last) return;

  const float scale_log2 = rsqrt(float(INK2_HEAD_DIM)) * M_LOG2E_F;

  constexpr auto sdesc = matmul2d_descriptor(
      BQ, BK, INK2_HEAD_DIM, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto odesc = matmul2d_descriptor(
      BQ, INK2_HEAD_DIM, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<sdesc, execution_simdgroups<FLASH_ATTN_64_SGROUPS>> sop;
  matmul2d<odesc, execution_simdgroups<FLASH_ATTN_64_SGROUPS>> oop;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
      (device bfloat *)q + (ulong)h * p.q_stride * INK2_HEAD_DIM,
      dextents<int32_t, 2>(INK2_HEAD_DIM, p.rows));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv_init(
      (device bfloat *)v_slab, dextents<int32_t, 2>(INK2_KV_DIM, p.k_count));
  tensor<threadgroup bfloat, extents<int32_t, BK, BQ>, tensor_inline> tp(
      smem.st.probs, extents<int32_t, BK, BQ>());

  auto qt = tq.slice(0, q0);
  auto vt0 = tv_init.slice(kv_h * INK2_HEAD_DIM, 0);
  auto acc = oop.get_destination_cooperative_tensor<decltype(tp), decltype(vt0), float>();

  uint row = sg * FLASH_ATTN_64_ROWS_PER_SG + (lane >> 1u);
  uint row_local = q0 + row;
  float rmax = -INFINITY, rsum = 0.0f;
  if (p.is_first) {
    for (uint16_t i = 0; i < acc.get_capacity(); i++)
      if (acc.is_valid_element(i)) acc[i] = 0.0f;
  } else {
    if (row_local < p.rows) {
      ulong mloff = ((ulong)row_local * INK2_HEADS + h) * 2u;
      rmax = slab_ml[mloff];
      rsum = slab_ml[mloff + 1u];
    }
    for (uint16_t i = 0; i < acc.get_capacity(); i++)
      if (acc.is_valid_element(i)) {
        auto at = acc.get_multidimensional_index(i);
        uint q_local = q0 + at[1];
        acc[i] = q_local < p.rows
                     ? out[(ulong)q_local * INK2_Q_DIM + h * INK2_HEAD_DIM + at[0]]
                     : 0.0f;
      }
  }

  for (uint k0 = k_lo; k0 < k_hi;) {
    uint local_k0 = k0 - p.k_start;
    uint chunk = min(BK, k_hi - k0);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk(
        (device bfloat *)k_slab, dextents<int32_t, 2>(INK2_KV_DIM, local_k0 + chunk));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv(
        (device bfloat *)v_slab, dextents<int32_t, 2>(INK2_KV_DIM, local_k0 + chunk));
    auto kt = tk.slice(kv_h * INK2_HEAD_DIM, local_k0);
    auto vt = tv.slice(kv_h * INK2_HEAD_DIM, local_k0);

    auto sc = sop.get_destination_cooperative_tensor<decltype(qt), decltype(kt), float>();
    sop.run(qt, kt, sc);

    bool all_visible = full_q && (chunk == BK) && (k0 + BK - 1u <= first_pos);
    bool no_rel = all_visible && (first_pos >= k0 + BK - 1u + INK2_REL_EXTENT);
    if (no_rel) {
      for (uint16_t i = 0; i < sc.get_capacity(); i++)
        if (sc.is_valid_element(i)) {
          auto at = sc.get_multidimensional_index(i);
          smem.scores[at[1] * BK + at[0]] = sc[i] * scale_log2;
        }
    } else if (all_visible) {
      uint cached_qr = 0xFFFFFFFFu;
      float4 r0 = 0, r1 = 0, r2 = 0, r3 = 0;
      for (uint16_t i = 0; i < sc.get_capacity(); i++)
        if (sc.is_valid_element(i)) {
          auto at = sc.get_multidimensional_index(i);
          uint kr = at[0], qr = at[1];
          uint q_local = q0 + qr;
          uint dist = (p.pos0 + q_local) - (k0 + kr);
          float val = sc[i] * scale_log2;
          if (dist < INK2_REL_EXTENT) {
            if (qr != cached_qr) {
              cached_qr = qr;
              device const float4 *rp =
                  (device const float4 *)(r_out + ((ulong)q_local * INK2_HEADS + h) * INK2_D_REL);
              r0 = rp[0] * M_LOG2E_F;
              r1 = rp[1] * M_LOG2E_F;
              r2 = rp[2] * M_LOG2E_F;
              r3 = rp[3] * M_LOG2E_F;
            }
            device const uint4 *pt = (device const uint4 *)(rel_proj_t + (ulong)dist * INK2_D_REL);
            uint4 q0p = pt[0], q1p = pt[1];
            val += dot(r0, bf16x4(q0p.xy)) + dot(r1, bf16x4(q0p.zw)) +
                   dot(r2, bf16x4(q1p.xy)) + dot(r3, bf16x4(q1p.zw));
          }
          smem.scores[qr * BK + kr] = val;
        }
    } else {
      uint cached_qr = 0xFFFFFFFFu;
      float4 r0 = 0, r1 = 0, r2 = 0, r3 = 0;
      for (uint16_t i = 0; i < sc.get_capacity(); i++)
        if (sc.is_valid_element(i)) {
          auto at = sc.get_multidimensional_index(i);
          uint kr = at[0], qr = at[1];
          uint q_local = q0 + qr;
          float val = -INFINITY;
          if (q_local < p.rows && kr < chunk) {
            uint qpos = p.pos0 + q_local, kpos = k0 + kr;
            if (kpos <= qpos) {
              val = sc[i] * scale_log2;
              uint dist = qpos - kpos;
              if (dist < INK2_REL_EXTENT) {
                if (qr != cached_qr) {
                  cached_qr = qr;
                  device const float4 *rp =
                      (device const float4 *)(r_out + ((ulong)q_local * INK2_HEADS + h) * INK2_D_REL);
                  r0 = rp[0] * M_LOG2E_F;
                  r1 = rp[1] * M_LOG2E_F;
                  r2 = rp[2] * M_LOG2E_F;
                  r3 = rp[3] * M_LOG2E_F;
                }
                device const uint4 *pt =
                    (device const uint4 *)(rel_proj_t + (ulong)dist * INK2_D_REL);
                uint4 q0p = pt[0], q1p = pt[1];
                val += dot(r0, bf16x4(q0p.xy)) + dot(r1, bf16x4(q0p.zw)) +
                       dot(r2, bf16x4(q1p.xy)) + dot(r3, bf16x4(q1p.zw));
              }
            }
          }
          smem.scores[qr * BK + kr] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (flash_attn_64x64_softmax(smem, sg, lane, !all_visible, rmax, rsum)) {
      for (uint16_t i = 0; i < acc.get_capacity(); i++)
        if (acc.is_valid_element(i))
          acc[i] *= smem.st.row_scale[acc.get_multidimensional_index(i)[1]];
    }
    oop.run(tp, vt, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    k0 += chunk;
  }

  if (!p.is_last) {
    if ((lane & 1u) == 0u && row_local < p.rows) {
      ulong mloff = ((ulong)row_local * INK2_HEADS + h) * 2u;
      slab_ml[mloff] = rmax;
      slab_ml[mloff + 1u] = rsum;
    }
    for (uint16_t i = 0; i < acc.get_capacity(); i++)
      if (acc.is_valid_element(i)) {
        auto at = acc.get_multidimensional_index(i);
        uint q_local = q0 + at[1];
        if (q_local < p.rows)
          out[(ulong)q_local * INK2_Q_DIM + h * INK2_HEAD_DIM + at[0]] = acc[i];
      }
    return;
  }

  if ((lane & 1u) == 0u && row_local < p.rows) {
    float sv = sink[(ulong)row_local * INK2_HEADS + h] * M_LOG2E_F;
    float fm = max(rmax, sv);
    float oscale = rmax == -INFINITY ? 0.0f : exp2(rmax - fm);
    float fl = rsum * oscale + exp2(sv - fm);
    smem.st.row_aux[row] = oscale;
    smem.st.row_scale[row] = fl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint16_t i = 0; i < acc.get_capacity(); i++)
    if (acc.is_valid_element(i)) {
      auto at = acc.get_multidimensional_index(i);
      uint q_local = q0 + at[1];
      if (q_local < p.rows) {
        float val = bf(acc[i] * smem.st.row_aux[at[1]] / smem.st.row_scale[at[1]]);
        ulong off = (ulong)q_local * INK2_Q_DIM + h * INK2_HEAD_DIM + at[0];
        out[off] = bf(val * sigm(gate[off]));
      }
    }
}

// MoE router (modeling_inkling2.py Inkling2TopKRouter): sigmoid scores, top-8
// selected by (score + bias), unbiased normalized weights times route_scale.
// One threadgroup of 128 threads per token row.
kernel void ink2_route_topk(device const float *logits [[buffer(0)]],
                            device const float *bias [[buffer(1)]],
                            device uint *out_ids [[buffer(2)]],
                            device float *out_weights [[buffer(3)]],
                            constant Ink2RouteParam &p [[buffer(4)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
  threadgroup float vals[INK2_ROUTE_SGS * INK2_TOPK];
  threadgroup uint idxs[INK2_ROUTE_SGS * INK2_TOPK];
  threadgroup float sel_dummy[INK2_TOPK];
  threadgroup float scores[INK2_EXPERTS];
  if (row >= p.rows || t >= p.experts) return;
  float sc = sigm(logits[(ulong)row * p.experts + t]);
  scores[t] = sc;
  float key = sc + bias[t];
  device uint *row_ids = out_ids + (ulong)row * p.topk;
  group_topk(key, t, p.topk, vals, idxs, row_ids, sel_dummy, t, p.experts);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float sum = 0.0f;
    for (uint k = 0; k < p.topk; k++) sum += scores[row_ids[k]];
    float inv = p.scale / (sum + INK2_ROUTE_EPS);
    device float *row_w = out_weights + (ulong)row * p.topk;
    for (uint k = 0; k < p.topk; k++) row_w[k] = scores[row_ids[k]] * inv;
  }
}

// Gathers FP32 token rows into BF16 pair order for MPP MoE matmul tiles.
// Grid: x = dim / 4, y = npairs.
kernel void ink2_moe_gather_bf16(device const float4 *x [[buffer(0)]],
                                 device const int *ptok [[buffer(1)]],
                                 device bfloat4 *out [[buffer(2)]],
                                 constant uint &dim4 [[buffer(3)]],
                                 uint2 i [[thread_position_in_grid]]) {
  int tok = ptok[i.y];
  out[(ulong)i.y * dim4 + i.x] = bfloat4(x[(ulong)tok * dim4 + i.x]);
}

// Parameters for fused m = 1 MoE down + combine + post-MLP sconv + residual add.
struct Ink2MoeDownM1Param {
  // Output width (2304), inner width (1152), current token position and ring rows.
  uint n, k, pos, ring_rows;
};

// MoE router for m = 1: computes top-8 biased experts and weights and writes
// tiles[0..7], ptok[0..7], pw[0..7] and tp[0..7] in one dispatch.
// Grid: 1 threadgroup of 128 threads.
kernel void ink2_route_topk_m1(device const float *logits [[buffer(0)]],
                               device const float *bias [[buffer(1)]],
                               device uint *out_ids [[buffer(2)]],
                               device float *out_weights [[buffer(3)]],
                               device int *ptok [[buffer(4)]],
                               device float *pw [[buffer(5)]],
                               device int *tp [[buffer(6)]],
                               device Ink2MoeTile *tiles [[buffer(7)]],
                               constant Ink2RouteParam &p [[buffer(8)]],
                               uint t [[thread_index_in_threadgroup]]) {
  threadgroup float vals[INK2_ROUTE_SGS * INK2_TOPK];
  threadgroup uint idxs[INK2_ROUTE_SGS * INK2_TOPK];
  threadgroup float sel_dummy[INK2_TOPK];
  threadgroup float scores[INK2_EXPERTS];
  if (t >= p.experts) return;
  float sc = sigm(logits[t]);
  scores[t] = sc;
  float key = sc + bias[t];
  group_topk(key, t, p.topk, vals, idxs, out_ids, sel_dummy, t, p.experts);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float sum = 0.0f;
    for (uint k = 0u; k < p.topk; k++) sum += scores[out_ids[k]];
    float inv = p.scale / (sum + INK2_ROUTE_EPS);
    for (uint k = 0u; k < p.topk; k++) {
      uint e = out_ids[k];
      float w = scores[e] * inv;
      out_weights[k] = w;
      ptok[k] = 0;
      pw[k] = w;
      tp[k] = int(k);
      tiles[k] = Ink2MoeTile{e, k, 1u, 0u};
    }
  }
}

// Reduces a float across a 16-lane half-simdgroup via butterfly shuffles.
inline float ink2_sum16(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

// Reduces a float across an 8-lane quarter-simdgroup via butterfly shuffles.
inline float ink2_sum8(float v) {
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

// Dedicated m = 1 NVFP4 w13 + softcapped SwiGLU kernel (16 lanes per gate/up
// pair -> 144 / 16 = 9 exact iterations, zero idle lanes, low register count).
// Grid: x = ceil(n / 32) = 72, y = 8 (routed expert slots). TG: 256 threads.
kernel void ink2_moe_nvfp4_up_m1(device const Ink2ExpertRef *experts [[buffer(0)]],
                                 device const float *factor13 [[buffer(1)]],
                                 device const float *x [[buffer(2)]],
                                 device const uint *route_ids [[buffer(3)]],
                                 device bfloat *h_out [[buffer(4)]],
                                 constant Ink2MoeParam &p [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint pair_in_sg = lane >> 4u;
  uint lane16 = lane & 15u;
  uint row = (tg.x * INK2_MV_SGS + sg) * INK2_MV_ROWS + pair_in_sg * 2u;
  if (row >= p.n) return;

  uint e = route_ids[tg.y];
  uint blocks = p.k / INK2_NVFP4_BLOCK;
  uint w_row_bytes = p.k / 2u;
  Ink2ExpertRef er = experts[e];
  device const uint2 *wg = (device const uint2 *)(er.w13 + (ulong)row * w_row_bytes);
  device const uint2 *wu = (device const uint2 *)(er.w13 + (ulong)(row + 1u) * w_row_bytes);
  device const uchar *seg = er.s13 + (ulong)row * blocks;
  device const uchar *seu = er.s13 + (ulong)(row + 1u) * blocks;
  float ef = factor13[e] * INK2_NVFP4_UNSCALE;
  device const float4 *xbase = (device const float4 *)x;

  float ag = 0.0f, au = 0.0f;
  for (uint c = lane16; c < blocks; c += 16u) {
    uint2 qg = wg[c], qu = wu[c];
    uchar scg = seg[c], scu = seu[c];
    float4 x0 = xbase[4u * c], x1 = xbase[4u * c + 1u], x2 = xbase[4u * c + 2u],
           x3 = xbase[4u * c + 3u];
    float4 a, b, d0, d1;
    ink2_fp4x8_raw(qg.x, a, b);
    ink2_fp4x8_raw(qg.y, d0, d1);
    float4 pg = a * x0 + b * x1 + d0 * x2 + d1 * x3;
    ag += (pg.x + pg.y + pg.z + pg.w) * ink2_fp8_raw(scg);
    ink2_fp4x8_raw(qu.x, a, b);
    ink2_fp4x8_raw(qu.y, d0, d1);
    float4 pu = a * x0 + b * x1 + d0 * x2 + d1 * x3;
    au += (pu.x + pu.y + pu.z + pu.w) * ink2_fp8_raw(scu);
  }
  float g0 = bf(ink2_sum16(ag) * ef);
  float u0 = bf(ink2_sum16(au) * ef);
  if (lane16 == 0u) {
    h_out[(ulong)tg.y * (p.n / 2u) + (row >> 1u)] =
        bfloat(ink2_softcapped_swiglu(g0, u0, p.gate_cap, p.up_cap));
  }
}

// Multi-vec NVFP4 w13 + softcapped SwiGLU for tiles with count <= 8.
// Uses 16 lanes per (gate, up) pair (144 / 16 = 9 exact iterations).
// Grid: x = ceil(n / 32) = 72, y = ntiles. Threadgroup: 256 threads (8 sgs).
kernel void ink2_moe_nvfp4_up_mv(device const Ink2ExpertRef *experts [[buffer(0)]],
                                 device const float *factor13 [[buffer(1)]],
                                 device const float *x [[buffer(2)]],
                                 device const int *ptok [[buffer(3)]],
                                 device const Ink2MoeTile *tiles [[buffer(4)]],
                                 device bfloat *h_out [[buffer(5)]],
                                 constant Ink2MoeParam &p [[buffer(6)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count == 0u || tl.count > INK2_MV_MAX_M) return;
  uint pair_in_sg = lane >> 4u;
  uint lane16 = lane & 15u;
  uint row = (tg.x * INK2_MV_SGS + sg) * INK2_MV_ROWS + pair_in_sg * 2u;
  if (row >= p.n) return;

  uint blocks = p.k / INK2_NVFP4_BLOCK;
  uint w_row_bytes = p.k / 2u;
  Ink2ExpertRef er = experts[tl.expert];
  device const uint2 *wg = (device const uint2 *)(er.w13 + (ulong)row * w_row_bytes);
  device const uint2 *wu = (device const uint2 *)(er.w13 + (ulong)(row + 1u) * w_row_bytes);
  device const uchar *seg = er.s13 + (ulong)row * blocks;
  device const uchar *seu = er.s13 + (ulong)(row + 1u) * blocks;
  float ef = factor13[tl.expert] * INK2_NVFP4_UNSCALE;
  uint inter = p.n / 2u, pair_col = row >> 1u;

#define INK2_NV_UP_EMIT(j, gv, uv)                                                       \
  {                                                                                      \
    float g0 = bf(ink2_sum16(gv) * ef), u0 = bf(ink2_sum16(uv) * ef);                    \
    if (lane16 == 0u)                                                                    \
      h_out[(ulong)(tl.start + j) * inter + pair_col] =                                  \
          bfloat(ink2_softcapped_swiglu(g0, u0, p.gate_cap, p.up_cap));                  \
  }
#define INK2_NV_UP_DOT(tk, av)                                                           \
  {                                                                                      \
    device const float4 *xr = (device const float4 *)(x + (ulong)tk * p.k) + 4u * c;     \
    float4 prod = a * xr[0] + b * xr[1] + d0 * xr[2] + d1 * xr[3];                       \
    av += (prod.x + prod.y + prod.z + prod.w) * sc;                                      \
  }

  if (tl.count == 1u) {
    float ag = 0.0f, au = 0.0f;
    device const float4 *xbase = (device const float4 *)(x + (ulong)uint(ptok[tl.start]) * p.k);
    for (uint c = lane16; c < blocks; c += 16u) {
      uint2 qg = wg[c], qu = wu[c];
      uchar scg = seg[c], scu = seu[c];
      float4 x0 = xbase[4u * c], x1 = xbase[4u * c + 1u], x2 = xbase[4u * c + 2u],
             x3 = xbase[4u * c + 3u];
      float4 a, b, d0, d1;
      ink2_fp4x8_raw(qg.x, a, b);
      ink2_fp4x8_raw(qg.y, d0, d1);
      float4 pg = a * x0 + b * x1 + d0 * x2 + d1 * x3;
      ag += (pg.x + pg.y + pg.z + pg.w) * ink2_fp8_raw(scg);
      ink2_fp4x8_raw(qu.x, a, b);
      ink2_fp4x8_raw(qu.y, d0, d1);
      float4 pu = a * x0 + b * x1 + d0 * x2 + d1 * x3;
      au += (pu.x + pu.y + pu.z + pu.w) * ink2_fp8_raw(scu);
    }
    INK2_NV_UP_EMIT(0u, ag, au);
    return;
  }

  if (tl.count == 2u) {
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    device const float4 *xb0 = (device const float4 *)(x + (ulong)uint(ptok[tl.start]) * p.k);
    device const float4 *xb1 = (device const float4 *)(x + (ulong)uint(ptok[tl.start + 1u]) * p.k);
    for (uint c = lane16; c < blocks; c += 16u) {
      uint2 qg = wg[c], qu = wu[c];
      uchar scg = seg[c], scu = seu[c];
      float4 x00 = xb0[4u * c], x01 = xb0[4u * c + 1u], x02 = xb0[4u * c + 2u],
             x03 = xb0[4u * c + 3u];
      float4 x10 = xb1[4u * c], x11 = xb1[4u * c + 1u], x12 = xb1[4u * c + 2u],
             x13 = xb1[4u * c + 3u];
      float4 a, b, d0, d1;
      float sc = ink2_fp8_raw(scg);
      ink2_fp4x8_raw(qg.x, a, b);
      ink2_fp4x8_raw(qg.y, d0, d1);
      float4 p0 = a * x00 + b * x01 + d0 * x02 + d1 * x03;
      float4 p1 = a * x10 + b * x11 + d0 * x12 + d1 * x13;
      ag0 += (p0.x + p0.y + p0.z + p0.w) * sc;
      ag1 += (p1.x + p1.y + p1.z + p1.w) * sc;
      sc = ink2_fp8_raw(scu);
      ink2_fp4x8_raw(qu.x, a, b);
      ink2_fp4x8_raw(qu.y, d0, d1);
      p0 = a * x00 + b * x01 + d0 * x02 + d1 * x03;
      p1 = a * x10 + b * x11 + d0 * x12 + d1 * x13;
      au0 += (p0.x + p0.y + p0.z + p0.w) * sc;
      au1 += (p1.x + p1.y + p1.z + p1.w) * sc;
    }
    INK2_NV_UP_EMIT(0u, ag0, au0);
    INK2_NV_UP_EMIT(1u, ag1, au1);
    return;
  }

  if (tl.count <= 4u) {
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    uint t0 = uint(ptok[tl.start]), t1 = uint(ptok[tl.start + 1u]),
         t2 = uint(ptok[tl.start + 2u]), t3 = tl.count > 3u ? uint(ptok[tl.start + 3u]) : 0u;
    for (uint c = lane16; c < blocks; c += 16u) {
      uint2 qg = wg[c], qu = wu[c];
      float4 a, b, d0, d1;
      float sc = ink2_fp8_raw(seg[c]);
      ink2_fp4x8_raw(qg.x, a, b);
      ink2_fp4x8_raw(qg.y, d0, d1);
      INK2_NV_UP_DOT(t0, ag0);
      INK2_NV_UP_DOT(t1, ag1);
      INK2_NV_UP_DOT(t2, ag2);
      if (tl.count > 3u) INK2_NV_UP_DOT(t3, ag3);
      sc = ink2_fp8_raw(seu[c]);
      ink2_fp4x8_raw(qu.x, a, b);
      ink2_fp4x8_raw(qu.y, d0, d1);
      INK2_NV_UP_DOT(t0, au0);
      INK2_NV_UP_DOT(t1, au1);
      INK2_NV_UP_DOT(t2, au2);
      if (tl.count > 3u) INK2_NV_UP_DOT(t3, au3);
    }
    INK2_NV_UP_EMIT(0u, ag0, au0);
    INK2_NV_UP_EMIT(1u, ag1, au1);
    INK2_NV_UP_EMIT(2u, ag2, au2);
    if (tl.count > 3u) INK2_NV_UP_EMIT(3u, ag3, au3);
    return;
  }

  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
  float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
  float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
  uint t0 = uint(ptok[tl.start]), t1 = uint(ptok[tl.start + 1u]),
       t2 = uint(ptok[tl.start + 2u]), t3 = uint(ptok[tl.start + 3u]),
       t4 = uint(ptok[tl.start + 4u]),
       t5 = tl.count > 5u ? uint(ptok[tl.start + 5u]) : 0u,
       t6 = tl.count > 6u ? uint(ptok[tl.start + 6u]) : 0u,
       t7 = tl.count > 7u ? uint(ptok[tl.start + 7u]) : 0u;
  for (uint c = lane16; c < blocks; c += 16u) {
    uint2 qg = wg[c], qu = wu[c];
    float4 a, b, d0, d1;
    float sc = ink2_fp8_raw(seg[c]);
    ink2_fp4x8_raw(qg.x, a, b);
    ink2_fp4x8_raw(qg.y, d0, d1);
    INK2_NV_UP_DOT(t0, ag0);
    INK2_NV_UP_DOT(t1, ag1);
    INK2_NV_UP_DOT(t2, ag2);
    INK2_NV_UP_DOT(t3, ag3);
    INK2_NV_UP_DOT(t4, ag4);
    if (tl.count > 5u) INK2_NV_UP_DOT(t5, ag5);
    if (tl.count > 6u) INK2_NV_UP_DOT(t6, ag6);
    if (tl.count > 7u) INK2_NV_UP_DOT(t7, ag7);
    sc = ink2_fp8_raw(seu[c]);
    ink2_fp4x8_raw(qu.x, a, b);
    ink2_fp4x8_raw(qu.y, d0, d1);
    INK2_NV_UP_DOT(t0, au0);
    INK2_NV_UP_DOT(t1, au1);
    INK2_NV_UP_DOT(t2, au2);
    INK2_NV_UP_DOT(t3, au3);
    INK2_NV_UP_DOT(t4, au4);
    if (tl.count > 5u) INK2_NV_UP_DOT(t5, au5);
    if (tl.count > 6u) INK2_NV_UP_DOT(t6, au6);
    if (tl.count > 7u) INK2_NV_UP_DOT(t7, au7);
  }
  INK2_NV_UP_EMIT(0u, ag0, au0);
  INK2_NV_UP_EMIT(1u, ag1, au1);
  INK2_NV_UP_EMIT(2u, ag2, au2);
  INK2_NV_UP_EMIT(3u, ag3, au3);
  INK2_NV_UP_EMIT(4u, ag4, au4);
  if (tl.count > 5u) INK2_NV_UP_EMIT(5u, ag5, au5);
  if (tl.count > 6u) INK2_NV_UP_EMIT(6u, ag6, au6);
  if (tl.count > 7u) INK2_NV_UP_EMIT(7u, ag7, au7);
#undef INK2_NV_UP_DOT
#undef INK2_NV_UP_EMIT
}

// Multi-vec NVFP4 w2 for tiles with count <= 8, reading BF16 intermediate
// activations and scaling outputs by each pair's routing weight.
// Uses 8 lanes per row (72 / 8 = 9 exact iterations).
// Grid: x = ceil(n / 32) = 72, y = ntiles. Threadgroup: 256 threads (8 sgs).
kernel void ink2_moe_nvfp4_down_mv(device const Ink2ExpertRef *experts [[buffer(0)]],
                                   device const float *factor2 [[buffer(1)]],
                                   device const bfloat *h [[buffer(2)]],
                                   device const float *pw [[buffer(3)]],
                                   device const Ink2MoeTile *tiles [[buffer(4)]],
                                   device float *y_out [[buffer(5)]],
                                   constant Ink2MoeParam &p [[buffer(6)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count == 0u || tl.count > INK2_MV_MAX_M) return;
  uint row_in_sg = lane >> 3u;
  uint lane8 = lane & 7u;
  uint r = (tg.x * INK2_MV_SGS + sg) * INK2_MV_ROWS + row_in_sg;
  if (r >= p.n) return;

  uint blocks = p.k / INK2_NVFP4_BLOCK;
  uint w_row_bytes = p.k / 2u;
  Ink2ExpertRef er = experts[tl.expert];
  device const uint2 *wr = (device const uint2 *)(er.w2 + (ulong)r * w_row_bytes);
  device const uchar *sr = er.s2 + (ulong)r * blocks;
  float ef = factor2[tl.expert] * INK2_NVFP4_UNSCALE;

#define INK2_NV_DN_EMIT(j, av)                                                           \
  {                                                                                      \
    float s = ink2_sum8(av) * ef;                                                        \
    if (lane8 == 0u)                                                                     \
      y_out[(ulong)(tl.start + j) * p.n + r] = bf(s) * pw[tl.start + j];                 \
  }
#define INK2_NV_DN_DOT(j, av)                                                            \
  {                                                                                      \
    device const bfloat4 *hr =                                                           \
        (device const bfloat4 *)(h + (ulong)(tl.start + j) * p.k) + 4u * c;              \
    float4 prod = a * float4(hr[0]) + b * float4(hr[1]) + d0 * float4(hr[2]) +           \
                  d1 * float4(hr[3]);                                                    \
    av += (prod.x + prod.y + prod.z + prod.w) * sc;                                      \
  }

  if (tl.count == 1u) {
    float acc = 0.0f;
    device const bfloat4 *hbase = (device const bfloat4 *)(h + (ulong)tl.start * p.k);
    for (uint c = lane8; c < blocks; c += 8u) {
      uint2 q = wr[c];
      float sc = ink2_fp8_raw(sr[c]);
      float4 x0 = float4(hbase[4u * c]), x1 = float4(hbase[4u * c + 1u]),
             x2 = float4(hbase[4u * c + 2u]), x3 = float4(hbase[4u * c + 3u]);
      float4 a, b, d0, d1;
      ink2_fp4x8_raw(q.x, a, b);
      ink2_fp4x8_raw(q.y, d0, d1);
      float4 prod = a * x0 + b * x1 + d0 * x2 + d1 * x3;
      acc += (prod.x + prod.y + prod.z + prod.w) * sc;
    }
    INK2_NV_DN_EMIT(0u, acc);
    return;
  }

  if (tl.count == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    device const bfloat4 *hb0 = (device const bfloat4 *)(h + (ulong)tl.start * p.k);
    device const bfloat4 *hb1 = (device const bfloat4 *)(h + (ulong)(tl.start + 1u) * p.k);
    for (uint c = lane8; c < blocks; c += 8u) {
      uint2 q = wr[c];
      float sc = ink2_fp8_raw(sr[c]);
      float4 a, b, d0, d1;
      ink2_fp4x8_raw(q.x, a, b);
      ink2_fp4x8_raw(q.y, d0, d1);
      float4 p0 = a * float4(hb0[4u * c]) + b * float4(hb0[4u * c + 1u]) +
                  d0 * float4(hb0[4u * c + 2u]) + d1 * float4(hb0[4u * c + 3u]);
      float4 p1 = a * float4(hb1[4u * c]) + b * float4(hb1[4u * c + 1u]) +
                  d0 * float4(hb1[4u * c + 2u]) + d1 * float4(hb1[4u * c + 3u]);
      a0 += (p0.x + p0.y + p0.z + p0.w) * sc;
      a1 += (p1.x + p1.y + p1.z + p1.w) * sc;
    }
    INK2_NV_DN_EMIT(0u, a0);
    INK2_NV_DN_EMIT(1u, a1);
    return;
  }

  if (tl.count <= 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint c = lane8; c < blocks; c += 8u) {
      uint2 q = wr[c];
      float sc = ink2_fp8_raw(sr[c]);
      float4 a, b, d0, d1;
      ink2_fp4x8_raw(q.x, a, b);
      ink2_fp4x8_raw(q.y, d0, d1);
      INK2_NV_DN_DOT(0u, a0);
      INK2_NV_DN_DOT(1u, a1);
      INK2_NV_DN_DOT(2u, a2);
      if (tl.count > 3u) INK2_NV_DN_DOT(3u, a3);
    }
    INK2_NV_DN_EMIT(0u, a0);
    INK2_NV_DN_EMIT(1u, a1);
    INK2_NV_DN_EMIT(2u, a2);
    if (tl.count > 3u) INK2_NV_DN_EMIT(3u, a3);
    return;
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint c = lane8; c < blocks; c += 8u) {
    uint2 q = wr[c];
    float sc = ink2_fp8_raw(sr[c]);
    float4 a, b, d0, d1;
    ink2_fp4x8_raw(q.x, a, b);
    ink2_fp4x8_raw(q.y, d0, d1);
    INK2_NV_DN_DOT(0u, a0);
    INK2_NV_DN_DOT(1u, a1);
    INK2_NV_DN_DOT(2u, a2);
    INK2_NV_DN_DOT(3u, a3);
    INK2_NV_DN_DOT(4u, a4);
    if (tl.count > 5u) INK2_NV_DN_DOT(5u, a5);
    if (tl.count > 6u) INK2_NV_DN_DOT(6u, a6);
    if (tl.count > 7u) INK2_NV_DN_DOT(7u, a7);
  }
  INK2_NV_DN_EMIT(0u, a0);
  INK2_NV_DN_EMIT(1u, a1);
  INK2_NV_DN_EMIT(2u, a2);
  INK2_NV_DN_EMIT(3u, a3);
  INK2_NV_DN_EMIT(4u, a4);
  if (tl.count > 5u) INK2_NV_DN_EMIT(5u, a5);
  if (tl.count > 6u) INK2_NV_DN_EMIT(6u, a6);
  if (tl.count > 7u) INK2_NV_DN_EMIT(7u, a7);
#undef INK2_NV_DN_DOT
#undef INK2_NV_DN_EMIT
}

// Fused m = 1 NVFP4 down, top-8 combine, post-MLP static short convolution,
// and residual add. Each threadgroup handles 4 output channels across all 8
// routed experts (1 simdgroup per expert, 8 lanes per row), summing in router
// slot order.
// Grid: ceil(dim / 4) = 576 threadgroups of 256 threads (8 simdgroups).
kernel void ink2_moe_nvfp4_down_combine_m1(device const Ink2ExpertRef *experts [[buffer(0)]],
                                           device const float *factor2 [[buffer(1)]],
                                           device const bfloat *h [[buffer(2)]],
                                           device const uint *route_ids [[buffer(3)]],
                                           device const float *route_w [[buffer(4)]],
                                           device float *ring [[buffer(5)]],
                                           device const float *sconv_w [[buffer(6)]],
                                           device const float *residual [[buffer(7)]],
                                           device float *cur_out [[buffer(8)]],
                                           constant Ink2MoeDownM1Param &p [[buffer(9)]],
                                           uint tg [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[INK2_TOPK][INK2_MV_ROWS];
  uint row0 = tg * INK2_MV_ROWS;
  uint row_in_sg = lane >> 3u;
  uint lane8 = lane & 7u;
  uint r = row0 + row_in_sg;

  if (r < p.n) {
    uint e = route_ids[sg];
    float rw = route_w[sg];
    uint blocks = p.k / INK2_NVFP4_BLOCK;
    uint w_row_bytes = p.k / 2u;
    Ink2ExpertRef er = experts[e];
    device const uint2 *wr = (device const uint2 *)(er.w2 + (ulong)r * w_row_bytes);
    device const uchar *sr = er.s2 + (ulong)r * blocks;
    float ef = factor2[e] * INK2_NVFP4_UNSCALE;
    device const bfloat4 *hbase = (device const bfloat4 *)(h + (ulong)sg * p.k);

    float acc = 0.0f;
    for (uint c = lane8; c < blocks; c += 8u) {
      uint2 q = wr[c];
      float sc = ink2_fp8_raw(sr[c]);
      float4 x0 = float4(hbase[4u * c]), x1 = float4(hbase[4u * c + 1u]),
             x2 = float4(hbase[4u * c + 2u]), x3 = float4(hbase[4u * c + 3u]);
      float4 a, b, d0, d1;
      ink2_fp4x8_raw(q.x, a, b);
      ink2_fp4x8_raw(q.y, d0, d1);
      float4 prod = a * x0 + b * x1 + d0 * x2 + d1 * x3;
      acc += (prod.x + prod.y + prod.z + prod.w) * sc;
    }
    float s = ink2_sum8(acc) * ef;
    if (lane8 == 0u) part[sg][row_in_sg] = bf(s) * rw;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < INK2_MV_ROWS) {
    uint col = row0 + lane;
    if (col < p.n) {
      float sum = 0.0f;
#pragma unroll
      for (uint k = 0u; k < INK2_TOPK; k++) sum += part[k][lane];
      float xt = bf(sum);
      device const float *wc = sconv_w + (ulong)col * INK2_SCONV_K;
      float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
      for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
        if (p.pos >= lag)
          csum += wc[INK2_SCONV_K - 1u - lag] *
                  ring[(ulong)((p.pos - lag) % p.ring_rows) * p.n + col];
      }
      ring[(ulong)(p.pos % p.ring_rows) * p.n + col] = xt;
      float sconv_out = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
      cur_out[col] = bf(residual[col] + sconv_out);
    }
  }
}

// Fused m = 1 MXFP8 down, top-8 combine, post-MLP static short convolution,
// and residual add for layers 20..23. Uses 8 lanes per row reading 16-byte
// half blocks (72 / 8 = 9 exact iterations), summing in router slot order.
// Grid: ceil(dim / 4) = 576 threadgroups of 256 threads (8 simdgroups).
kernel void ink2_moe_mxfp8_down_combine_m1(device const Ink2ExpertRef *experts [[buffer(0)]],
                                           device const bfloat *h [[buffer(1)]],
                                           device const uint *route_ids [[buffer(2)]],
                                           device const float *route_w [[buffer(3)]],
                                           device float *ring [[buffer(4)]],
                                           device const float *sconv_w [[buffer(5)]],
                                           device const float *residual [[buffer(6)]],
                                           device float *cur_out [[buffer(7)]],
                                           constant Ink2MoeDownM1Param &p [[buffer(8)]],
                                           uint tg [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[INK2_TOPK][INK2_MV_ROWS];
  uint row0 = tg * INK2_MV_ROWS;
  uint row_in_sg = lane >> 3u;
  uint lane8 = lane & 7u;
  uint r = row0 + row_in_sg;

  if (r < p.n) {
    uint e = route_ids[sg];
    float rw = route_w[sg];
    uint blocks = p.k / INK2_MXFP8_BLOCK;
    uint half_blocks = blocks * 2u;
    Ink2ExpertRef er = experts[e];
    device const uint4 *wr = (device const uint4 *)(er.w2 + (ulong)r * p.k);
    device const uchar *sr = er.s2 + (ulong)r * blocks;
    device const bfloat4 *hbase = (device const bfloat4 *)(h + (ulong)sg * p.k);

    float acc = 0.0f;
    for (uint c = lane8; c < half_blocks; c += 8u) {
      uint4 q = wr[c];
      float sc = e8m0(sr[c >> 1u]);
      device const bfloat4 *hr = hbase + 4u * c;
      float4 prod = fp8x4(q.x) * float4(hr[0]) + fp8x4(q.y) * float4(hr[1]) +
                    fp8x4(q.z) * float4(hr[2]) + fp8x4(q.w) * float4(hr[3]);
      acc += (prod.x + prod.y + prod.z + prod.w) * sc;
    }
    float s = ink2_sum8(acc) * INK2_FP8_SCALE;
    if (lane8 == 0u) part[sg][row_in_sg] = bf(s) * rw;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < INK2_MV_ROWS) {
    uint col = row0 + lane;
    if (col < p.n) {
      float sum = 0.0f;
#pragma unroll
      for (uint k = 0u; k < INK2_TOPK; k++) sum += part[k][lane];
      float xt = bf(sum);
      device const float *wc = sconv_w + (ulong)col * INK2_SCONV_K;
      float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
      for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
        if (p.pos >= lag)
          csum += wc[INK2_SCONV_K - 1u - lag] *
                  ring[(ulong)((p.pos - lag) % p.ring_rows) * p.n + col];
      }
      ring[(ulong)(p.pos % p.ring_rows) * p.n + col] = xt;
      float sconv_out = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
      cur_out[col] = bf(residual[col] + sconv_out);
    }
  }
}

// Dedicated m = 1 MXFP8 w13 + softcapped SwiGLU kernel (16 lanes per gate/up
// pair reading 16-byte half blocks -> 144 / 16 = 9 exact iterations, zero tail).
// Grid: x = ceil(n / 32) = 72, y = 8 (routed expert slots). TG: 256 threads.
kernel void ink2_moe_mxfp8_up_m1(device const Ink2ExpertRef *experts [[buffer(0)]],
                                 device const float *x [[buffer(1)]],
                                 device const uint *route_ids [[buffer(2)]],
                                 device bfloat *h_out [[buffer(3)]],
                                 constant Ink2MoeParam &p [[buffer(4)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint pair_in_sg = lane >> 4u;
  uint lane16 = lane & 15u;
  uint row = (tg.x * INK2_MV_SGS + sg) * INK2_MV_ROWS + pair_in_sg * 2u;
  if (row >= p.n) return;

  uint e = route_ids[tg.y];
  uint blocks = p.k / INK2_MXFP8_BLOCK;
  uint half_blocks = blocks * 2u;
  Ink2ExpertRef er = experts[e];
  device const uint4 *wg = (device const uint4 *)(er.w13 + (ulong)row * p.k);
  device const uint4 *wu = (device const uint4 *)(er.w13 + (ulong)(row + 1u) * p.k);
  device const uchar *seg = er.s13 + (ulong)row * blocks;
  device const uchar *seu = er.s13 + (ulong)(row + 1u) * blocks;
  device const float4 *xbase = (device const float4 *)x;

  float ag = 0.0f, au = 0.0f;
  for (uint c = lane16; c < half_blocks; c += 16u) {
    uint4 qg = wg[c], qu = wu[c];
    uchar scg = seg[c >> 1u], scu = seu[c >> 1u];
    float4 x0 = xbase[4u * c], x1 = xbase[4u * c + 1u], x2 = xbase[4u * c + 2u],
           x3 = xbase[4u * c + 3u];
    float4 pg = fp8x4(qg.x) * x0 + fp8x4(qg.y) * x1 + fp8x4(qg.z) * x2 + fp8x4(qg.w) * x3;
    ag += (pg.x + pg.y + pg.z + pg.w) * e8m0(scg);
    float4 pu = fp8x4(qu.x) * x0 + fp8x4(qu.y) * x1 + fp8x4(qu.z) * x2 + fp8x4(qu.w) * x3;
    au += (pu.x + pu.y + pu.z + pu.w) * e8m0(scu);
  }
  float g0 = bf(ink2_sum16(ag) * INK2_FP8_SCALE);
  float u0 = bf(ink2_sum16(au) * INK2_FP8_SCALE);
  if (lane16 == 0u) {
    h_out[(ulong)tg.y * (p.n / 2u) + (row >> 1u)] =
        bfloat(ink2_softcapped_swiglu(g0, u0, p.gate_cap, p.up_cap));
  }
}

// Multi-vec MXFP8 w13 + softcapped SwiGLU for layers 20..23 (tile count <= 8).
// Uses 16 lanes per (gate, up) pair on 16-byte half blocks (144 / 16 = 9
// exact iterations).
// Grid: x = ceil(n / 32) = 72, y = ntiles. Threadgroup: 256 threads (8 sgs).
kernel void ink2_moe_mxfp8_up_mv(device const Ink2ExpertRef *experts [[buffer(0)]],
                                 device const float *x [[buffer(1)]],
                                 device const int *ptok [[buffer(2)]],
                                 device const Ink2MoeTile *tiles [[buffer(3)]],
                                 device bfloat *h_out [[buffer(4)]],
                                 constant Ink2MoeParam &p [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count == 0u || tl.count > INK2_MV_MAX_M) return;
  uint pair_in_sg = lane >> 4u;
  uint lane16 = lane & 15u;
  uint row = (tg.x * INK2_MV_SGS + sg) * INK2_MV_ROWS + pair_in_sg * 2u;
  if (row >= p.n) return;

  uint blocks = p.k / INK2_MXFP8_BLOCK;
  uint half_blocks = blocks * 2u;
  Ink2ExpertRef er = experts[tl.expert];
  device const uint4 *wg = (device const uint4 *)(er.w13 + (ulong)row * p.k);
  device const uint4 *wu = (device const uint4 *)(er.w13 + (ulong)(row + 1u) * p.k);
  device const uchar *seg = er.s13 + (ulong)row * blocks;
  device const uchar *seu = er.s13 + (ulong)(row + 1u) * blocks;
  uint inter = p.n / 2u, pair_col = row >> 1u;

#define INK2_MX_UP_EMIT(j, gv, uv)                                                       \
  {                                                                                      \
    float g0 = bf(ink2_sum16(gv) * INK2_FP8_SCALE),                                      \
          u0 = bf(ink2_sum16(uv) * INK2_FP8_SCALE);                                      \
    if (lane16 == 0u)                                                                    \
      h_out[(ulong)(tl.start + j) * inter + pair_col] =                                  \
          bfloat(ink2_softcapped_swiglu(g0, u0, p.gate_cap, p.up_cap));                  \
  }
#define INK2_MX_UP_DOT(tk, av)                                                           \
  {                                                                                      \
    device const float4 *xr = (device const float4 *)(x + (ulong)tk * p.k) + 4u * c;     \
    float4 prod = w0 * xr[0] + w1 * xr[1] + w2 * xr[2] + w3 * xr[3];                     \
    av += (prod.x + prod.y + prod.z + prod.w) * sc;                                      \
  }

  if (tl.count == 1u) {
    float ag = 0.0f, au = 0.0f;
    device const float4 *xbase = (device const float4 *)(x + (ulong)uint(ptok[tl.start]) * p.k);
    for (uint c = lane16; c < half_blocks; c += 16u) {
      uint4 qg = wg[c], qu = wu[c];
      uchar scg = seg[c >> 1u], scu = seu[c >> 1u];
      float4 x0 = xbase[4u * c], x1 = xbase[4u * c + 1u], x2 = xbase[4u * c + 2u],
             x3 = xbase[4u * c + 3u];
      float4 pg = fp8x4(qg.x) * x0 + fp8x4(qg.y) * x1 + fp8x4(qg.z) * x2 + fp8x4(qg.w) * x3;
      ag += (pg.x + pg.y + pg.z + pg.w) * e8m0(scg);
      float4 pu = fp8x4(qu.x) * x0 + fp8x4(qu.y) * x1 + fp8x4(qu.z) * x2 + fp8x4(qu.w) * x3;
      au += (pu.x + pu.y + pu.z + pu.w) * e8m0(scu);
    }
    INK2_MX_UP_EMIT(0u, ag, au);
    return;
  }

  if (tl.count <= 4u) {
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    uint t0 = uint(ptok[tl.start]), t1 = uint(ptok[tl.start + 1u]),
         t2 = tl.count > 2u ? uint(ptok[tl.start + 2u]) : 0u,
         t3 = tl.count > 3u ? uint(ptok[tl.start + 3u]) : 0u;
    for (uint c = lane16; c < half_blocks; c += 16u) {
      uint4 qg = wg[c], qu = wu[c];
      float sc = e8m0(seg[c >> 1u]);
      float4 w0 = fp8x4(qg.x), w1 = fp8x4(qg.y), w2 = fp8x4(qg.z), w3 = fp8x4(qg.w);
      INK2_MX_UP_DOT(t0, ag0);
      INK2_MX_UP_DOT(t1, ag1);
      if (tl.count > 2u) INK2_MX_UP_DOT(t2, ag2);
      if (tl.count > 3u) INK2_MX_UP_DOT(t3, ag3);
      sc = e8m0(seu[c >> 1u]);
      w0 = fp8x4(qu.x);
      w1 = fp8x4(qu.y);
      w2 = fp8x4(qu.z);
      w3 = fp8x4(qu.w);
      INK2_MX_UP_DOT(t0, au0);
      INK2_MX_UP_DOT(t1, au1);
      if (tl.count > 2u) INK2_MX_UP_DOT(t2, au2);
      if (tl.count > 3u) INK2_MX_UP_DOT(t3, au3);
    }
    INK2_MX_UP_EMIT(0u, ag0, au0);
    INK2_MX_UP_EMIT(1u, ag1, au1);
    if (tl.count > 2u) INK2_MX_UP_EMIT(2u, ag2, au2);
    if (tl.count > 3u) INK2_MX_UP_EMIT(3u, ag3, au3);
    return;
  }

  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
  float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
  float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
  uint t0 = uint(ptok[tl.start]), t1 = uint(ptok[tl.start + 1u]),
       t2 = uint(ptok[tl.start + 2u]), t3 = uint(ptok[tl.start + 3u]),
       t4 = uint(ptok[tl.start + 4u]),
       t5 = tl.count > 5u ? uint(ptok[tl.start + 5u]) : 0u,
       t6 = tl.count > 6u ? uint(ptok[tl.start + 6u]) : 0u,
       t7 = tl.count > 7u ? uint(ptok[tl.start + 7u]) : 0u;
  for (uint c = lane16; c < half_blocks; c += 16u) {
    uint4 qg = wg[c], qu = wu[c];
    float sc = e8m0(seg[c >> 1u]);
    float4 w0 = fp8x4(qg.x), w1 = fp8x4(qg.y), w2 = fp8x4(qg.z), w3 = fp8x4(qg.w);
    INK2_MX_UP_DOT(t0, ag0);
    INK2_MX_UP_DOT(t1, ag1);
    INK2_MX_UP_DOT(t2, ag2);
    INK2_MX_UP_DOT(t3, ag3);
    INK2_MX_UP_DOT(t4, ag4);
    if (tl.count > 5u) INK2_MX_UP_DOT(t5, ag5);
    if (tl.count > 6u) INK2_MX_UP_DOT(t6, ag6);
    if (tl.count > 7u) INK2_MX_UP_DOT(t7, ag7);
    sc = e8m0(seu[c >> 1u]);
    w0 = fp8x4(qu.x);
    w1 = fp8x4(qu.y);
    w2 = fp8x4(qu.z);
    w3 = fp8x4(qu.w);
    INK2_MX_UP_DOT(t0, au0);
    INK2_MX_UP_DOT(t1, au1);
    INK2_MX_UP_DOT(t2, au2);
    INK2_MX_UP_DOT(t3, au3);
    INK2_MX_UP_DOT(t4, au4);
    if (tl.count > 5u) INK2_MX_UP_DOT(t5, au5);
    if (tl.count > 6u) INK2_MX_UP_DOT(t6, au6);
    if (tl.count > 7u) INK2_MX_UP_DOT(t7, au7);
  }
  INK2_MX_UP_EMIT(0u, ag0, au0);
  INK2_MX_UP_EMIT(1u, ag1, au1);
  INK2_MX_UP_EMIT(2u, ag2, au2);
  INK2_MX_UP_EMIT(3u, ag3, au3);
  INK2_MX_UP_EMIT(4u, ag4, au4);
  if (tl.count > 5u) INK2_MX_UP_EMIT(5u, ag5, au5);
  if (tl.count > 6u) INK2_MX_UP_EMIT(6u, ag6, au6);
  if (tl.count > 7u) INK2_MX_UP_EMIT(7u, ag7, au7);
#undef INK2_MX_UP_DOT
#undef INK2_MX_UP_EMIT
}

// Multi-vec MXFP8 w2 for layers 20..23 (tile count <= 8), reading BF16
// intermediate activations and scaling outputs by routing weight.
// Uses 8 lanes per row on 16-byte half blocks (72 / 8 = 9 exact iterations).
// Grid: x = ceil(n / 32) = 72, y = ntiles. Threadgroup: 256 threads (8 sgs).
kernel void ink2_moe_mxfp8_down_mv(device const Ink2ExpertRef *experts [[buffer(0)]],
                                   device const bfloat *h [[buffer(1)]],
                                   device const float *pw [[buffer(2)]],
                                   device const Ink2MoeTile *tiles [[buffer(3)]],
                                   device float *y_out [[buffer(4)]],
                                   constant Ink2MoeParam &p [[buffer(5)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count == 0u || tl.count > INK2_MV_MAX_M) return;
  uint row_in_sg = lane >> 3u;
  uint lane8 = lane & 7u;
  uint r = (tg.x * INK2_MV_SGS + sg) * INK2_MV_ROWS + row_in_sg;
  if (r >= p.n) return;

  uint blocks = p.k / INK2_MXFP8_BLOCK;
  uint half_blocks = blocks * 2u;
  Ink2ExpertRef er = experts[tl.expert];
  device const uint4 *wr = (device const uint4 *)(er.w2 + (ulong)r * p.k);
  device const uchar *sr = er.s2 + (ulong)r * blocks;

#define INK2_MX_DN_EMIT(j, av)                                                           \
  {                                                                                      \
    float s = ink2_sum8(av) * INK2_FP8_SCALE;                                            \
    if (lane8 == 0u)                                                                     \
      y_out[(ulong)(tl.start + j) * p.n + r] = bf(s) * pw[tl.start + j];                 \
  }
#define INK2_MX_DN_DOT(j, av)                                                            \
  {                                                                                      \
    device const bfloat4 *hr =                                                           \
        (device const bfloat4 *)(h + (ulong)(tl.start + j) * p.k) + 4u * c;              \
    float4 prod = w0 * float4(hr[0]) + w1 * float4(hr[1]) + w2 * float4(hr[2]) +         \
                  w3 * float4(hr[3]);                                                    \
    av += (prod.x + prod.y + prod.z + prod.w) * sc;                                      \
  }

  if (tl.count == 1u) {
    float acc = 0.0f;
    device const bfloat4 *hbase = (device const bfloat4 *)(h + (ulong)tl.start * p.k);
    for (uint c = lane8; c < half_blocks; c += 8u) {
      uint4 q = wr[c];
      float sc = e8m0(sr[c >> 1u]);
      device const bfloat4 *hr = hbase + 4u * c;
      float4 prod = fp8x4(q.x) * float4(hr[0]) + fp8x4(q.y) * float4(hr[1]) +
                    fp8x4(q.z) * float4(hr[2]) + fp8x4(q.w) * float4(hr[3]);
      acc += (prod.x + prod.y + prod.z + prod.w) * sc;
    }
    INK2_MX_DN_EMIT(0u, acc);
    return;
  }

  if (tl.count <= 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint c = lane8; c < half_blocks; c += 8u) {
      uint4 q = wr[c];
      float sc = e8m0(sr[c >> 1u]);
      float4 w0 = fp8x4(q.x), w1 = fp8x4(q.y), w2 = fp8x4(q.z), w3 = fp8x4(q.w);
      INK2_MX_DN_DOT(0u, a0);
      INK2_MX_DN_DOT(1u, a1);
      if (tl.count > 2u) INK2_MX_DN_DOT(2u, a2);
      if (tl.count > 3u) INK2_MX_DN_DOT(3u, a3);
    }
    INK2_MX_DN_EMIT(0u, a0);
    INK2_MX_DN_EMIT(1u, a1);
    if (tl.count > 2u) INK2_MX_DN_EMIT(2u, a2);
    if (tl.count > 3u) INK2_MX_DN_EMIT(3u, a3);
    return;
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint c = lane8; c < half_blocks; c += 8u) {
    uint4 q = wr[c];
    float sc = e8m0(sr[c >> 1u]);
    float4 w0 = fp8x4(q.x), w1 = fp8x4(q.y), w2 = fp8x4(q.z), w3 = fp8x4(q.w);
    INK2_MX_DN_DOT(0u, a0);
    INK2_MX_DN_DOT(1u, a1);
    INK2_MX_DN_DOT(2u, a2);
    INK2_MX_DN_DOT(3u, a3);
    INK2_MX_DN_DOT(4u, a4);
    if (tl.count > 5u) INK2_MX_DN_DOT(5u, a5);
    if (tl.count > 6u) INK2_MX_DN_DOT(6u, a6);
    if (tl.count > 7u) INK2_MX_DN_DOT(7u, a7);
  }
  INK2_MX_DN_EMIT(0u, a0);
  INK2_MX_DN_EMIT(1u, a1);
  INK2_MX_DN_EMIT(2u, a2);
  INK2_MX_DN_EMIT(3u, a3);
  INK2_MX_DN_EMIT(4u, a4);
  if (tl.count > 5u) INK2_MX_DN_EMIT(5u, a5);
  if (tl.count > 6u) INK2_MX_DN_EMIT(6u, a6);
  if (tl.count > 7u) INK2_MX_DN_EMIT(7u, a7);
#undef INK2_MX_DN_DOT
#undef INK2_MX_DN_EMIT
}

// Raw NVFP4 half-tile loaded into registers for software-pipelined GEMM staging.
struct Ink2Nvfp4RawHalf {
  uint4 q;
  uchar s0, s1;
  bool valid;
};

// Loads 32 raw NVFP4 weights (16 bytes) and their 2 FP8 scales for one thread.
inline Ink2Nvfp4RawHalf ink2_load_nvfp4_raw(device const uchar *we, device const uchar *se,
                                            uint n0, uint k0, uint n, uint k, uint t) {
  uint r_local = t >> 1u, half_k = t & 1u;
  uint r = n0 + r_local;
  Ink2Nvfp4RawHalf h;
  h.valid = (r < n);
  if (h.valid) {
    uint w_row_bytes = k >> 1u, blocks = k / INK2_NVFP4_BLOCK;
    uint k_off = k0 + half_k * INK2_STAGE_HALF_K;
    uint b0 = k_off / INK2_NVFP4_BLOCK;
    h.q = *(device const uint4 *)(we + (ulong)r * w_row_bytes + (k_off >> 1u));
    h.s0 = se[(ulong)r * blocks + b0];
    h.s1 = se[(ulong)r * blocks + b0 + 1u];
  } else {
    h.q = uint4(0u);
    h.s0 = 0u;
    h.s1 = 0u;
  }
  return h;
}

// Decodes one preloaded NVFP4 half-tile into threadgroup BF16 memory without
// per-block unscaling (the exact power-of-2 2^22 factor is folded into ef).
inline void ink2_store_nvfp4_raw(Ink2Nvfp4RawHalf h, threadgroup bfloat *ws, uint t) {
  uint r_local = t >> 1u, half_k = t & 1u;
  threadgroup bfloat4 *dst =
      (threadgroup bfloat4 *)(ws + r_local * INK2_MM_TILE + half_k * INK2_STAGE_HALF_K);
  if (h.valid) {
    float sc0 = ink2_fp8_raw(h.s0);
    float sc1 = ink2_fp8_raw(h.s1);
    float4 a, b, c, d;
    ink2_fp4x8_raw(h.q.x, a, b);
    dst[0] = bfloat4(a * sc0);
    dst[1] = bfloat4(b * sc0);
    ink2_fp4x8_raw(h.q.y, c, d);
    dst[2] = bfloat4(c * sc0);
    dst[3] = bfloat4(d * sc0);
    ink2_fp4x8_raw(h.q.z, a, b);
    dst[4] = bfloat4(a * sc1);
    dst[5] = bfloat4(b * sc1);
    ink2_fp4x8_raw(h.q.w, c, d);
    dst[6] = bfloat4(c * sc1);
    dst[7] = bfloat4(d * sc1);
  } else {
    for (uint i = 0u; i < INK2_STAGE_VEC4S; i++) dst[i] = bfloat4(bfloat(0.0f));
  }
}

// Raw MXFP8 half-tile loaded into registers for software-pipelined GEMM staging.
struct Ink2Mxfp8RawHalf {
  uint4 q0, q1;
  uchar s;
  bool valid;
};

// Loads 32 raw MXFP8 weights (32 bytes) and their UE8M0 scale for one thread.
inline Ink2Mxfp8RawHalf ink2_load_mxfp8_raw(device const uchar *we, device const uchar *se,
                                            uint n0, uint k0, uint n, uint k, uint t) {
  uint r_local = t >> 1u, half_k = t & 1u;
  uint r = n0 + r_local;
  Ink2Mxfp8RawHalf h;
  h.valid = (r < n);
  if (h.valid) {
    uint blocks = k / INK2_MXFP8_BLOCK;
    uint k_off = k0 + half_k * INK2_STAGE_HALF_K;
    uint b0 = k_off / INK2_MXFP8_BLOCK;
    device const uint4 *wr = (device const uint4 *)(we + (ulong)r * k + k_off);
    h.q0 = wr[0];
    h.q1 = wr[1];
    h.s = se[(ulong)r * blocks + b0];
  } else {
    h.q0 = uint4(0u);
    h.q1 = uint4(0u);
    h.s = 0u;
  }
  return h;
}

// Decodes one preloaded MXFP8 half-tile into threadgroup BF16 memory without
// per-block 2^8 unscaling (folded into the GEMM epilogue).
inline void ink2_store_mxfp8_raw(Ink2Mxfp8RawHalf h, threadgroup bfloat *ws, uint t) {
  uint r_local = t >> 1u, half_k = t & 1u;
  threadgroup bfloat4 *dst =
      (threadgroup bfloat4 *)(ws + r_local * INK2_MM_TILE + half_k * INK2_STAGE_HALF_K);
  if (h.valid) {
    float sc = e8m0(h.s);
    dst[0] = bfloat4(fp8x4(h.q0.x) * sc);
    dst[1] = bfloat4(fp8x4(h.q0.y) * sc);
    dst[2] = bfloat4(fp8x4(h.q0.z) * sc);
    dst[3] = bfloat4(fp8x4(h.q0.w) * sc);
    dst[4] = bfloat4(fp8x4(h.q1.x) * sc);
    dst[5] = bfloat4(fp8x4(h.q1.y) * sc);
    dst[6] = bfloat4(fp8x4(h.q1.z) * sc);
    dst[7] = bfloat4(fp8x4(h.q1.w) * sc);
  } else {
    for (uint i = 0u; i < INK2_STAGE_VEC4S; i++) dst[i] = bfloat4(bfloat(0.0f));
  }
}

// Shared threadgroup buffer aliased between 64x64 BF16 weight staging (8 KiB)
// and 64x64 FP32 SwiGLU output staging (16 KiB) for 2x TG occupancy.
union Ink2MoeUpSmem {
  bfloat ws[INK2_MM_TILE * INK2_MM_TILE];
  float out_tile[INK2_MM_TILE * INK2_MM_TILE];
};

// Tiled MPP NVFP4 w13 + softcapped SwiGLU for tiles with count > 8 (up to 64).
// Grid: x = n / 64, y = ntiles. Threadgroup: 128 threads (4 simdgroups).
kernel void ink2_moe_nvfp4_up_mm(device const Ink2ExpertRef *experts [[buffer(0)]],
                                 device const float *factor13 [[buffer(1)]],
                                 device const bfloat *x_bf16 [[buffer(2)]],
                                 device const Ink2MoeTile *tiles [[buffer(3)]],
                                 device bfloat *h_out [[buffer(4)]],
                                 constant Ink2MoeParam &p [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count <= INK2_MV_MAX_M) return;

  threadgroup Ink2MoeUpSmem smem;
  constexpr auto desc = matmul2d_descriptor(
      INK2_MM_TILE, INK2_MM_TILE, INK2_MM_TILE, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      (device bfloat *)x_bf16, dextents<int32_t, 2>(p.k, p.npairs + INK2_MM_TILE));
  tensor<threadgroup bfloat, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> tw(
      smem.ws, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  uint n0 = tg.x * INK2_MM_TILE;
  Ink2ExpertRef er = experts[tl.expert];
  device const uchar *we = er.w13;
  device const uchar *se = er.s13;
  float ef = factor13[tl.expert] * INK2_NVFP4_UNSCALE;

  Ink2Nvfp4RawHalf cur = ink2_load_nvfp4_raw(we, se, n0, 0u, p.n, p.k, t);
  for (uint k0 = 0u; k0 < p.k; k0 += INK2_MM_TILE) {
    ink2_store_nvfp4_raw(cur, smem.ws, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + INK2_MM_TILE < p.k)
      cur = ink2_load_nvfp4_raw(we, se, n0, k0 + INK2_MM_TILE, p.n, p.k, t);
    auto a = tx.slice(k0, tl.start);
    op.run(a, tw, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tensor<threadgroup float, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> to(
      smem.out_tile, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());
  c.store(to);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint inter = p.n / 2u, pair_col0 = n0 / 2u;
  constexpr uint HALF_TILE = INK2_MM_TILE / 2u;
  for (uint idx = t; idx < tl.count * HALF_TILE; idx += INK2_MM_SIMDGROUPS * INK2_SIMD) {
    uint r = idx / HALF_TILE, j = idx % HALF_TILE;
    float g = bf(smem.out_tile[r * INK2_MM_TILE + 2u * j] * ef);
    float u = bf(smem.out_tile[r * INK2_MM_TILE + 2u * j + 1u] * ef);
    h_out[(ulong)(tl.start + r) * inter + pair_col0 + j] =
        bfloat(ink2_softcapped_swiglu(g, u, p.gate_cap, p.up_cap));
  }
}

// Tiled MPP NVFP4 w2 for tiles with count > 8 (up to 64).
// Grid: x = n / 64, y = ntiles. Threadgroup: 128 threads (4 simdgroups).
kernel void ink2_moe_nvfp4_down_mm(device const Ink2ExpertRef *experts [[buffer(0)]],
                                   device const float *factor2 [[buffer(1)]],
                                   device const bfloat *h_bf16 [[buffer(2)]],
                                   device const float *pw [[buffer(3)]],
                                   device const Ink2MoeTile *tiles [[buffer(4)]],
                                   device float *y_out [[buffer(5)]],
                                   constant Ink2MoeParam &p [[buffer(6)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint t [[thread_index_in_threadgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count <= INK2_MV_MAX_M) return;

  threadgroup bfloat ws[INK2_MM_TILE * INK2_MM_TILE];
  constexpr auto desc = matmul2d_descriptor(
      INK2_MM_TILE, INK2_MM_TILE, INK2_MM_TILE, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      (device bfloat *)h_bf16, dextents<int32_t, 2>(p.k, p.npairs + INK2_MM_TILE));
  tensor<threadgroup bfloat, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> tw(
      ws, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  uint n0 = tg.x * INK2_MM_TILE;
  Ink2ExpertRef er = experts[tl.expert];
  device const uchar *we = er.w2;
  device const uchar *se = er.s2;
  float ef = factor2[tl.expert] * INK2_NVFP4_UNSCALE;

  Ink2Nvfp4RawHalf cur = ink2_load_nvfp4_raw(we, se, n0, 0u, p.n, p.k, t);
  for (uint k0 = 0u; k0 < p.k; k0 += INK2_MM_TILE) {
    ink2_store_nvfp4_raw(cur, ws, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + INK2_MM_TILE < p.k)
      cur = ink2_load_nvfp4_raw(we, se, n0, k0 + INK2_MM_TILE, p.n, p.k, t);
    auto a = tx.slice(k0, tl.start);
    op.run(a, tw, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint16_t i = 0; i < c.get_capacity(); i++) {
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = n0 + at[0], r = at[1];
      if (r < tl.count && col < p.n) {
        uint pair = tl.start + r;
        y_out[(ulong)pair * p.n + col] = bf(c[i] * ef) * pw[pair];
      }
    }
  }
}

// Tiled MPP MXFP8 w13 + softcapped SwiGLU for layers 20..23 (tile count > 8).
// Grid: x = n / 64, y = ntiles. Threadgroup: 128 threads (4 simdgroups).
kernel void ink2_moe_mxfp8_up_mm(device const Ink2ExpertRef *experts [[buffer(0)]],
                                 device const bfloat *x_bf16 [[buffer(1)]],
                                 device const Ink2MoeTile *tiles [[buffer(2)]],
                                 device bfloat *h_out [[buffer(3)]],
                                 constant Ink2MoeParam &p [[buffer(4)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count <= INK2_MV_MAX_M) return;

  threadgroup Ink2MoeUpSmem smem;
  constexpr auto desc = matmul2d_descriptor(
      INK2_MM_TILE, INK2_MM_TILE, INK2_MM_TILE, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      (device bfloat *)x_bf16, dextents<int32_t, 2>(p.k, p.npairs + INK2_MM_TILE));
  tensor<threadgroup bfloat, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> tw(
      smem.ws, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  uint n0 = tg.x * INK2_MM_TILE;
  Ink2ExpertRef er = experts[tl.expert];
  device const uchar *we = er.w13;
  device const uchar *se = er.s13;

  Ink2Mxfp8RawHalf cur = ink2_load_mxfp8_raw(we, se, n0, 0u, p.n, p.k, t);
  for (uint k0 = 0u; k0 < p.k; k0 += INK2_MM_TILE) {
    ink2_store_mxfp8_raw(cur, smem.ws, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + INK2_MM_TILE < p.k)
      cur = ink2_load_mxfp8_raw(we, se, n0, k0 + INK2_MM_TILE, p.n, p.k, t);
    auto a = tx.slice(k0, tl.start);
    op.run(a, tw, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tensor<threadgroup float, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> to(
      smem.out_tile, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());
  c.store(to);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint inter = p.n / 2u, pair_col0 = n0 / 2u;
  constexpr uint HALF_TILE = INK2_MM_TILE / 2u;
  for (uint idx = t; idx < tl.count * HALF_TILE; idx += INK2_MM_SIMDGROUPS * INK2_SIMD) {
    uint r = idx / HALF_TILE, j = idx % HALF_TILE;
    float g = bf(smem.out_tile[r * INK2_MM_TILE + 2u * j] * INK2_FP8_SCALE);
    float u = bf(smem.out_tile[r * INK2_MM_TILE + 2u * j + 1u] * INK2_FP8_SCALE);
    h_out[(ulong)(tl.start + r) * inter + pair_col0 + j] =
        bfloat(ink2_softcapped_swiglu(g, u, p.gate_cap, p.up_cap));
  }
}

// Tiled MPP MXFP8 w2 for layers 20..23 (tile count > 8, up to 64).
// Grid: x = n / 64, y = ntiles. Threadgroup: 128 threads (4 simdgroups).
kernel void ink2_moe_mxfp8_down_mm(device const Ink2ExpertRef *experts [[buffer(0)]],
                                   device const bfloat *h_bf16 [[buffer(1)]],
                                   device const float *pw [[buffer(2)]],
                                   device const Ink2MoeTile *tiles [[buffer(3)]],
                                   device float *y_out [[buffer(4)]],
                                   constant Ink2MoeParam &p [[buffer(5)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint t [[thread_index_in_threadgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count <= INK2_MV_MAX_M) return;

  threadgroup bfloat ws[INK2_MM_TILE * INK2_MM_TILE];
  constexpr auto desc = matmul2d_descriptor(
      INK2_MM_TILE, INK2_MM_TILE, INK2_MM_TILE, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      (device bfloat *)h_bf16, dextents<int32_t, 2>(p.k, p.npairs + INK2_MM_TILE));
  tensor<threadgroup bfloat, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> tw(
      ws, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  uint n0 = tg.x * INK2_MM_TILE;
  Ink2ExpertRef er = experts[tl.expert];
  device const uchar *we = er.w2;
  device const uchar *se = er.s2;

  Ink2Mxfp8RawHalf cur = ink2_load_mxfp8_raw(we, se, n0, 0u, p.n, p.k, t);
  for (uint k0 = 0u; k0 < p.k; k0 += INK2_MM_TILE) {
    ink2_store_mxfp8_raw(cur, ws, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + INK2_MM_TILE < p.k)
      cur = ink2_load_mxfp8_raw(we, se, n0, k0 + INK2_MM_TILE, p.n, p.k, t);
    auto a = tx.slice(k0, tl.start);
    op.run(a, tw, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint16_t i = 0; i < c.get_capacity(); i++) {
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = n0 + at[0], r = at[1];
      if (r < tl.count && col < p.n) {
        uint pair = tl.start + r;
        y_out[(ulong)pair * p.n + col] = bf(c[i] * INK2_FP8_SCALE) * pw[pair];
      }
    }
  }
}

// Sums each token's top-k routed expert outputs in FP32 and rounds to BF16
// (modeling_inkling2.py Inkling2Experts). Grid: x = dim, y = rows.
kernel void ink2_moe_combine(device const float *y_pair [[buffer(0)]],
                             device const int *tp [[buffer(1)]],
                             device float *out [[buffer(2)]],
                             constant Ink2MoeCombineParam &p [[buffer(3)]],
                             uint2 i [[thread_position_in_grid]]) {
  if (i.x >= p.dim || i.y >= p.rows) return;
  float sum = 0.0f;
  for (uint k = 0; k < p.topk; k++) {
    int pair = tp[(ulong)i.y * p.topk + k];
    sum += y_pair[(ulong)pair * p.dim + i.x];
  }
  out[(ulong)i.y * p.dim + i.x] = bf(sum);
}

// Copies `count` floats from `src` to `dst`. Grid: count.
kernel void ink2_copy(device const float *src [[buffer(0)]],
                      device float *dst [[buffer(1)]],
                      constant uint &count [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  dst[i] = src[i];
}

// Residual addition: out = a + b, optionally rounded to BF16.
// Grid: total elements.
kernel void ink2_add(device const float *a [[buffer(0)]],
                     device const float *b [[buffer(1)]],
                     device float *out [[buffer(2)]],
                     constant uint2 &count_round [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  if (i >= count_round.x) return;
  float v = a[i] + b[i];
  out[i] = count_round.y ? bf(v) : v;
}

// Groups up to 16 tokens' top-8 routed (token, expert) pairs on GPU into one
// tile per active expert for decode and verification batches.
// Grid: 1 threadgroup of 128 threads (one thread per expert 0..127).
kernel void ink2_moe_group(device const uint *route_ids [[buffer(0)]],
                           device const float *route_w [[buffer(1)]],
                           device int *ptok [[buffer(2)]],
                           device float *pw [[buffer(3)]],
                           device int *tp [[buffer(4)]],
                           device Ink2MoeTile *tiles [[buffer(5)]],
                           constant uint2 &m_topk [[buffer(6)]],
                           uint t [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_pairs[INK2_ROUTE_SGS];
  threadgroup uint sg_tiles[INK2_ROUTE_SGS];
  uint m = m_topk.x, topk = m_topk.y;
  uint npairs = m * topk;
  uint cnt = 0;
  for (uint p = 0; p < npairs; p++) {
    if (route_ids[p] == t) cnt++;
  }
  uint p_in_sg = simd_prefix_exclusive_sum(cnt);
  uint p_sg_tot = simd_sum(cnt);
  uint has = cnt > 0u ? 1u : 0u;
  uint t_in_sg = simd_prefix_exclusive_sum(has);
  uint t_sg_tot = simd_sum(has);
  if (lane == 0) {
    sg_pairs[sg] = p_sg_tot;
    sg_tiles[sg] = t_sg_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint p_base = 0, t_base = 0, total_tiles = 0;
  for (uint g = 0; g < INK2_ROUTE_SGS; g++) {
    if (g < sg) {
      p_base += sg_pairs[g];
      t_base += sg_tiles[g];
    }
    total_tiles += sg_tiles[g];
  }
  if (cnt > 0u) {
    uint start = p_base + p_in_sg;
    uint tidx = t_base + t_in_sg;
    tiles[tidx] = Ink2MoeTile{t, start, cnt, 0u};
    uint out = start;
    for (uint p = 0; p < npairs; p++) {
      if (route_ids[p] == t) {
        ptok[out] = int(p / topk);
        pw[out] = route_w[p];
        tp[p] = int(out);
        out++;
      }
    }
  }
  for (uint idx = total_tiles + t; idx < npairs; idx += INK2_EXPERTS)
    tiles[idx] = Ink2MoeTile{0u, 0u, 0u, 0u};
}

// Parameters for fused BF16 unembed + softcap (rows 1..8).
struct Ink2UnembedParam {
  // Batch rows (1..8), unpadded vocabulary size, input width, output stride.
  uint m, vocab, k, ldy;
  // Softcap bound (30.0) and its reciprocal.
  float cap, inv_cap;
};

// Single-row fused BF16 unembed and softcap (cap * tanh(x / cap)).
// Caches x in threadgroup memory and processes 4x32 = 128 vocab rows per TG
// so 922 MB unembed streams at full DRAM bandwidth without TG launch stalls.
// Grid: x = ceil(vocab / 128), y = 1, z = 1. Threadgroup: 256 threads (8 sgs).
kernel void ink2_unembed_softcap_m1(device const ushort *w [[buffer(0)]],
                                    device const float *x [[buffer(1)]],
                                    device float *y [[buffer(2)]],
                                    constant Ink2UnembedParam &p [[buffer(3)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 xs[INK2_DIM / 4u];
  uint dim4 = p.k / 4u;
  device const float4 *xr = (device const float4 *)x;
  for (uint i = t; i < dim4; i += INK2_MV_SGS * INK2_SIMD) xs[i] = xr[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint chunks = p.k / 8u;
  for (uint b = 0u; b < 4u; b++) {
    uint row = ((tg * 4u + b) * INK2_MV_SGS + sg) * INK2_MV_ROWS;
    if (row >= p.vocab) return;
    device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.k);
    float4 acc = float4(0.0f);
    for (uint c = lane; c < chunks; c += INK2_SIMD) {
      uint4 q[4];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
      float4 x0 = xs[2u * c], x1 = xs[2u * c + 1u];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
        float4 d = bf16x4(q[r].xy) * x0 + bf16x4(q[r].zw) * x1;
        acc[r] += d.x + d.y + d.z + d.w;
      }
    }
    acc = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
    if (lane < 4u && row + lane < p.vocab)
      y[row + lane] = p.cap * tanh(acc[lane] * p.inv_cap);
  }
}

// Fused BF16 unembed and softcap (cap * tanh(x / cap)) for 2..8 rows.
// Grid: x = ceil(vocab / 32), y = 1, z = 1. Threadgroup: 256 threads (8 sgs).
kernel void ink2_unembed_softcap(device const ushort *w [[buffer(0)]],
                                 device const float *x [[buffer(1)]],
                                 device float *y [[buffer(2)]],
                                 constant Ink2UnembedParam &p [[buffer(3)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint row = (tg * INK2_MV_SGS + sg) * INK2_MV_ROWS;
  if (row >= p.vocab) return;
  uint chunks = p.k / 8u;
  device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.k);

#define INK2_UN_DOT(j, av)                                                             \
  {                                                                                    \
    device const float4 *xr = (device const float4 *)(x + (ulong)(j) * p.k);           \
    float4 d = w0 * xr[2u * c] + w1v * xr[2u * c + 1u];                                \
    av[r] += d.x + d.y + d.z + d.w;                                                    \
  }
#define INK2_UN_EMIT(j, av)                                                            \
  {                                                                                    \
    float4 s = float4(simd_sum(av.x), simd_sum(av.y), simd_sum(av.z), simd_sum(av.w)); \
    if (lane < 4u && row + lane < p.vocab)                                             \
      y[(ulong)(j) * p.ldy + row + lane] = p.cap * tanh(s[lane] * p.inv_cap);          \
  }

  if (p.m <= 4u) {
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    device const float4 *xr0 = (device const float4 *)x;
    device const float4 *xr1 = (device const float4 *)(x + p.k);
    device const float4 *xr2 = (device const float4 *)(x + 2ul * p.k);
    device const float4 *xr3 = (device const float4 *)(x + 3ul * p.k);
    for (uint c = lane; c < chunks; c += INK2_SIMD) {
      uint4 q[4];
#pragma unroll
      for (uint r = 0; r < 4; r++) q[r] = wr[r * chunks + c];
      float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
      float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
      float4 x20 = (p.m > 2u) ? xr2[2u * c] : float4(0);
      float4 x21 = (p.m > 2u) ? xr2[2u * c + 1u] : float4(0);
      float4 x30 = (p.m > 3u) ? xr3[2u * c] : float4(0);
      float4 x31 = (p.m > 3u) ? xr3[2u * c + 1u] : float4(0);
#pragma unroll
      for (uint r = 0; r < 4; r++) {
        float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
        float4 d0 = w0 * x00 + w1v * x01;
        a0[r] += d0.x + d0.y + d0.z + d0.w;
        float4 d1 = w0 * x10 + w1v * x11;
        a1[r] += d1.x + d1.y + d1.z + d1.w;
        if (p.m > 2u) {
          float4 d2 = w0 * x20 + w1v * x21;
          a2[r] += d2.x + d2.y + d2.z + d2.w;
        }
        if (p.m > 3u) {
          float4 d3 = w0 * x30 + w1v * x31;
          a3[r] += d3.x + d3.y + d3.z + d3.w;
        }
      }
    }
    INK2_UN_EMIT(0u, a0);
    INK2_UN_EMIT(1u, a1);
    if (p.m > 2u) INK2_UN_EMIT(2u, a2);
    if (p.m > 3u) INK2_UN_EMIT(3u, a3);
    return;
  }

  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  device const float4 *xr0 = (device const float4 *)x;
  device const float4 *xr1 = (device const float4 *)(x + p.k);
  device const float4 *xr2 = (device const float4 *)(x + 2ul * p.k);
  device const float4 *xr3 = (device const float4 *)(x + 3ul * p.k);
  device const float4 *xr4 = (device const float4 *)(x + 4ul * p.k);
  device const float4 *xr5 = (device const float4 *)(x + 5ul * p.k);
  device const float4 *xr6 = (device const float4 *)(x + 6ul * p.k);
  device const float4 *xr7 = (device const float4 *)(x + 7ul * p.k);
  for (uint c = lane; c < chunks; c += INK2_SIMD) {
    uint4 q[4];
#pragma unroll
    for (uint r = 0; r < 4; r++) q[r] = wr[r * chunks + c];
    float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
    float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
    float4 x20 = xr2[2u * c], x21 = xr2[2u * c + 1u];
    float4 x30 = xr3[2u * c], x31 = xr3[2u * c + 1u];
#pragma unroll
    for (uint r = 0; r < 4; r++) {
      float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
      float4 d0 = w0 * x00 + w1v * x01;
      a0[r] += d0.x + d0.y + d0.z + d0.w;
      float4 d1 = w0 * x10 + w1v * x11;
      a1[r] += d1.x + d1.y + d1.z + d1.w;
      float4 d2 = w0 * x20 + w1v * x21;
      a2[r] += d2.x + d2.y + d2.z + d2.w;
      float4 d3 = w0 * x30 + w1v * x31;
      a3[r] += d3.x + d3.y + d3.z + d3.w;
    }
    float4 x40 = xr4[2u * c], x41 = xr4[2u * c + 1u];
    float4 x50 = (p.m > 5u) ? xr5[2u * c] : float4(0);
    float4 x51 = (p.m > 5u) ? xr5[2u * c + 1u] : float4(0);
    float4 x60 = (p.m > 6u) ? xr6[2u * c] : float4(0);
    float4 x61 = (p.m > 6u) ? xr6[2u * c + 1u] : float4(0);
    float4 x70 = (p.m > 7u) ? xr7[2u * c] : float4(0);
    float4 x71 = (p.m > 7u) ? xr7[2u * c + 1u] : float4(0);
#pragma unroll
    for (uint r = 0; r < 4; r++) {
      float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
      float4 d4 = w0 * x40 + w1v * x41;
      a4[r] += d4.x + d4.y + d4.z + d4.w;
      if (p.m > 5u) {
        float4 d5 = w0 * x50 + w1v * x51;
        a5[r] += d5.x + d5.y + d5.z + d5.w;
      }
      if (p.m > 6u) {
        float4 d6 = w0 * x60 + w1v * x61;
        a6[r] += d6.x + d6.y + d6.z + d6.w;
      }
      if (p.m > 7u) {
        float4 d7 = w0 * x70 + w1v * x71;
        a7[r] += d7.x + d7.y + d7.z + d7.w;
      }
    }
  }
  INK2_UN_EMIT(0u, a0);
  INK2_UN_EMIT(1u, a1);
  INK2_UN_EMIT(2u, a2);
  INK2_UN_EMIT(3u, a3);
  INK2_UN_EMIT(4u, a4);
  if (p.m > 5u) INK2_UN_EMIT(5u, a5);
  if (p.m > 6u) INK2_UN_EMIT(6u, a6);
  if (p.m > 7u) INK2_UN_EMIT(7u, a7);
#undef INK2_UN_DOT
#undef INK2_UN_EMIT
}

// Final logit softcap (modeling_inkling2.py Inkling2Softcap):
// logits = cap * tanh(logits / cap) on rows of `vocab` unpadded logits.
// Grid: x = vocab, y = rows.
kernel void ink2_logit_softcap(device float *logits [[buffer(0)]],
                               constant Ink2SoftcapParam &p [[buffer(1)]],
                               uint2 i [[thread_position_in_grid]]) {
  if (i.x >= p.vocab || i.y >= p.rows) return;
  ulong idx = (ulong)i.y * p.stride + i.x;
  logits[idx] = p.cap * tanh(logits[idx] / p.cap);
}

// ---- optimized decode, verify and multi-request kernels ----

constant constexpr uint INK2_ATTEND_MULTI_ROWS = 4u;
constant constexpr uint INK2_R_DIM = INK2_HEADS * INK2_D_REL;
constant constexpr uint INK2_SCONV_DYN_DIM = INK2_KV_HEADS * INK2_SCONV_K;
constant constexpr uint INK2_QGRS_Q_END = INK2_Q_DIM;
constant constexpr uint INK2_QGRS_G_END = 2u * INK2_Q_DIM;
constant constexpr uint INK2_QGRS_R_END = 2u * INK2_Q_DIM + INK2_R_DIM;
constant constexpr uint INK2_QGRS_TOTAL = INK2_QGRS_R_END + INK2_HEADS;
constant constexpr uint INK2_KV_DYN_TOTAL = INK2_KV_DIM + INK2_SCONV_DYN_DIM;

// Shared-KV FlashDecoding partition for contiguous multi-row verification
// (batched == 0, rows = 2..16, BF16 KV). Groups all TGs sharing one (kv_h,
// part) adjacently in tg.x so KV partitions stay in L2 across heads and rows.
// Grid: (8 * 3 * ceil(rows / 4), nparts, 1), TG: (128, 1, 1).
kernel void ink2_attend_part_rel_multi(device const bfloat *q [[buffer(0)]],
                                       device const bfloat *k_cache [[buffer(1)]],
                                       device const bfloat *v_cache [[buffer(2)]],
                                       device const float *r_out [[buffer(3)]],
                                       device const ushort *rel_proj_t [[buffer(4)]],
                                       device float *part [[buffer(5)]],
                                       constant Ink2AttendDecodeParam &p [[buffer(6)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  uint row_chunks = (p.rows + INK2_ATTEND_MULTI_ROWS - 1u) / INK2_ATTEND_MULTI_ROWS;
  uint tiles_per_kh = INK2_GQA * row_chunks;
  uint tile = tg.x;
  uint kv_h = tile / tiles_per_kh;
  uint rem = tile - kv_h * tiles_per_kh;
  uint g = rem / row_chunks;
  uint rc = rem - g * row_chunks;
  uint h = kv_h * INK2_GQA + g;
  uint r0 = rc * INK2_ATTEND_MULTI_ROWS;
  uint part_idx = tg.y;
  if (kv_h >= INK2_KV_HEADS || r0 >= p.rows || part_idx >= p.nparts) return;
  uint nr = min(INK2_ATTEND_MULTI_ROWS, p.rows - r0);

  uint first_pos = p.pos0 + r0;
  uint last_pos = first_pos + nr - 1u;
  uint kv_lo = (p.window && first_pos + 1u > p.window) ? (first_pos + 1u - p.window) : 0u;
  uint kv_hi = last_pos + 1u;
  uint total_k = kv_hi - kv_lo;
  uint per_part = (total_k + p.nparts - 1u) / p.nparts;
  uint k_start = kv_lo + part_idx * per_part;
  uint k_end = min(kv_hi, k_start + per_part);
  if (k_start >= k_end) {
    if (sg < nr) {
      device float *dst =
          part + (((ulong)(r0 + sg) * INK2_HEADS + h) * p.part_stride + part_idx) *
                     INK2_PART_FLOATS;
      if (lane == 0u) dst[0] = -INFINITY, dst[1] = 0.0f;
      ((device float4 *)(dst + 2))[lane] = float4(0.0f);
    }
    return;
  }

  float scale_log2 = rsqrt(float(INK2_HEAD_DIM)) * M_LOG2E_F;
  float4 qv[INK2_ATTEND_MULTI_ROWS];
  float r_rel[INK2_ATTEND_MULTI_ROWS];
  float m_run[INK2_ATTEND_MULTI_ROWS];
  float l_run[INK2_ATTEND_MULTI_ROWS];
  float4 o_run[INK2_ATTEND_MULTI_ROWS];
  for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
    if (ri < nr) {
      uint row = r0 + ri;
      device const bfloat4 *qp =
          (device const bfloat4 *)(q + ((ulong)h * p.q_stride + row) * INK2_HEAD_DIM);
      qv[ri] = float4(qp[lane]) * scale_log2;
      r_rel[ri] = (lane < INK2_D_REL)
                      ? r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + lane] * M_LOG2E_F
                      : 0.0f;
    } else {
      qv[ri] = float4(0.0f);
      r_rel[ri] = 0.0f;
    }
    m_run[ri] = -INFINITY;
    l_run[ri] = 0.0f;
    o_run[ri] = float4(0.0f);
  }

  device const ulong *page_addrs = p.page_shift ? (device const ulong *)k_cache : nullptr;
  uint page_mask = p.page_shift ? ((1u << p.page_shift) - 1u) : 0u;
  uint cached_page = 0xFFFFFFFFu;
  ulong cached_page_base = 0u;

  bool all_visible = (k_end <= first_pos + 1u) &&
                     (!p.window || k_start + p.window > last_pos);
  bool no_rel = all_visible && (first_pos >= (k_end - 1u) + INK2_REL_EXTENT);

  for (uint j = k_start + sg; j < k_end; j += INK2_DECODE_SGS) {
    device const bfloat *k_row;
    device const bfloat *v_row;
    if (p.page_shift) {
      uint p_idx = j >> p.page_shift;
      if (p_idx != cached_page) {
        cached_page = p_idx;
        cached_page_base = page_addrs[p_idx];
      }
      ulong kv_off = (ulong)(j & page_mask) * INK2_KV_DIM + kv_h * INK2_HEAD_DIM;
      k_row = (device const bfloat *)(cached_page_base + p.k_slice_off) + kv_off;
      v_row = (device const bfloat *)(cached_page_base + p.v_slice_off) + kv_off;
    } else {
      uint slot = p.ring_rows ? (j % p.ring_rows) : j;
      ulong kv_off = (ulong)slot * INK2_KV_DIM + kv_h * INK2_HEAD_DIM;
      k_row = k_cache + kv_off;
      v_row = v_cache + kv_off;
    }
    float4 kv = float4(((device const bfloat4 *)k_row)[lane]);
    float4 vv = float4(((device const bfloat4 *)v_row)[lane]);
    if (no_rel) {
#pragma unroll
      for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
        if (ri < nr) {
          float s = simd_sum(dot(qv[ri], kv));
          float mn = max(m_run[ri], s);
          float a = m_run[ri] == -INFINITY ? 0.0f : exp2(m_run[ri] - mn);
          float b = exp2(s - mn);
          o_run[ri] = o_run[ri] * a + vv * b;
          l_run[ri] = l_run[ri] * a + b;
          m_run[ri] = mn;
        }
      }
    } else if (all_visible) {
#pragma unroll
      for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
        if (ri < nr) {
          uint dist = (first_pos + ri) - j;
          float pw = (dist < INK2_REL_EXTENT && lane < INK2_D_REL)
                         ? bf16f(rel_proj_t[(ulong)dist * INK2_D_REL + lane])
                         : 0.0f;
          float s = simd_sum(dot(qv[ri], kv) + r_rel[ri] * pw);
          float mn = max(m_run[ri], s);
          float a = m_run[ri] == -INFINITY ? 0.0f : exp2(m_run[ri] - mn);
          float b = exp2(s - mn);
          o_run[ri] = o_run[ri] * a + vv * b;
          l_run[ri] = l_run[ri] * a + b;
          m_run[ri] = mn;
        }
      }
    } else {
#pragma unroll
      for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
        if (ri < nr) {
          uint qpos = first_pos + ri;
          if (j <= qpos && (!p.window || j + p.window > qpos)) {
            uint dist = qpos - j;
            float pw = (dist < INK2_REL_EXTENT && lane < INK2_D_REL)
                           ? bf16f(rel_proj_t[(ulong)dist * INK2_D_REL + lane])
                           : 0.0f;
            float s = simd_sum(dot(qv[ri], kv) + r_rel[ri] * pw);
            float mn = max(m_run[ri], s);
            float a = m_run[ri] == -INFINITY ? 0.0f : exp2(m_run[ri] - mn);
            float b = exp2(s - mn);
            o_run[ri] = o_run[ri] * a + vv * b;
            l_run[ri] = l_run[ri] * a + b;
            m_run[ri] = mn;
          }
        }
      }
    }
  }

  threadgroup float sg_m[INK2_ATTEND_MULTI_ROWS][INK2_DECODE_SGS];
  threadgroup float sg_l[INK2_ATTEND_MULTI_ROWS][INK2_DECODE_SGS];
  threadgroup float4 sg_o[INK2_ATTEND_MULTI_ROWS][INK2_DECODE_SGS][INK2_SIMD];
  for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
    if (lane == 0u) sg_m[ri][sg] = m_run[ri], sg_l[ri][sg] = l_run[ri];
    sg_o[ri][sg][lane] = o_run[ri];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < nr) {
    uint ri = sg;
    float m_all = max(max(sg_m[ri][0], sg_m[ri][1]), max(sg_m[ri][2], sg_m[ri][3]));
    float l_all = 0.0f;
    float4 o_all = float4(0.0f);
    if (m_all > -INFINITY) {
      for (uint s = 0u; s < INK2_DECODE_SGS; s++) {
        if (sg_m[ri][s] == -INFINITY) continue;
        float w = exp2(sg_m[ri][s] - m_all);
        l_all += sg_l[ri][s] * w;
        o_all += sg_o[ri][s][lane] * w;
      }
    }
    device float *dst =
        part + (((ulong)(r0 + ri) * INK2_HEADS + h) * p.part_stride + part_idx) *
                   INK2_PART_FLOATS;
    if (lane == 0u) dst[0] = (m_all > -INFINITY) ? (m_all * M_LN2_F) : -INFINITY, dst[1] = l_all;
    ((device float4 *)(dst + 2))[lane] = o_all;
  }
}

// Shared-KV FlashDecoding partition for contiguous multi-row verification
// (batched == 0, rows = 2..16, packed FP8 KV).
// Grid: (8 * 3 * ceil(rows / 4), nparts, 1), TG: (128, 1, 1).
kernel void ink2_attend_part_fp8_rel_multi(device const bfloat *q [[buffer(0)]],
                                           device const uchar *k_cache [[buffer(1)]],
                                           device const uchar *v_cache [[buffer(2)]],
                                           device const float *r_out [[buffer(3)]],
                                           device const ushort *rel_proj_t [[buffer(4)]],
                                           device float *part [[buffer(5)]],
                                           constant Ink2AttendDecodeParam &p [[buffer(6)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
  uint row_chunks = (p.rows + INK2_ATTEND_MULTI_ROWS - 1u) / INK2_ATTEND_MULTI_ROWS;
  uint tiles_per_kh = INK2_GQA * row_chunks;
  uint tile = tg.x;
  uint kv_h = tile / tiles_per_kh;
  uint rem = tile - kv_h * tiles_per_kh;
  uint g = rem / row_chunks;
  uint rc = rem - g * row_chunks;
  uint h = kv_h * INK2_GQA + g;
  uint r0 = rc * INK2_ATTEND_MULTI_ROWS;
  uint part_idx = tg.y;
  if (kv_h >= INK2_KV_HEADS || r0 >= p.rows || part_idx >= p.nparts) return;
  uint nr = min(INK2_ATTEND_MULTI_ROWS, p.rows - r0);

  uint first_pos = p.pos0 + r0;
  uint last_pos = first_pos + nr - 1u;
  uint kv_lo = (p.window && first_pos + 1u > p.window) ? (first_pos + 1u - p.window) : 0u;
  uint kv_hi = last_pos + 1u;
  uint total_k = kv_hi - kv_lo;
  uint per_part = (total_k + p.nparts - 1u) / p.nparts;
  uint k_start = kv_lo + part_idx * per_part;
  uint k_end = min(kv_hi, k_start + per_part);
  if (k_start >= k_end) {
    if (sg < nr) {
      device float *dst =
          part + (((ulong)(r0 + sg) * INK2_HEADS + h) * p.part_stride + part_idx) *
                     INK2_PART_FLOATS;
      if (lane == 0u) dst[0] = -INFINITY, dst[1] = 0.0f;
      ((device float4 *)(dst + 2))[lane] = float4(0.0f);
    }
    return;
  }

  float scale_log2 = rsqrt(float(INK2_HEAD_DIM)) * M_LOG2E_F;
  float4 qv[INK2_ATTEND_MULTI_ROWS];
  float r_rel[INK2_ATTEND_MULTI_ROWS];
  float m_run[INK2_ATTEND_MULTI_ROWS];
  float l_run[INK2_ATTEND_MULTI_ROWS];
  float4 o_run[INK2_ATTEND_MULTI_ROWS];
  for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
    if (ri < nr) {
      uint row = r0 + ri;
      device const bfloat4 *qp =
          (device const bfloat4 *)(q + ((ulong)h * p.q_stride + row) * INK2_HEAD_DIM);
      qv[ri] = float4(qp[lane]) * scale_log2;
      r_rel[ri] = (lane < INK2_D_REL)
                      ? r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + lane] * M_LOG2E_F
                      : 0.0f;
    } else {
      qv[ri] = float4(0.0f);
      r_rel[ri] = 0.0f;
    }
    m_run[ri] = -INFINITY;
    l_run[ri] = 0.0f;
    o_run[ri] = float4(0.0f);
  }

  device const ulong *page_addrs = p.page_shift ? (device const ulong *)k_cache : nullptr;
  uint page_mask = p.page_shift ? ((1u << p.page_shift) - 1u) : 0u;
  uint cached_page = 0xFFFFFFFFu;
  ulong cached_page_base = 0u;

  bool all_visible = (k_end <= first_pos + 1u) &&
                     (!p.window || k_start + p.window > last_pos);
  bool no_rel = all_visible && (first_pos >= (k_end - 1u) + INK2_REL_EXTENT);

  for (uint j = k_start + sg; j < k_end; j += INK2_DECODE_SGS) {
    device const uchar *krow;
    device const uchar *vrow;
    if (p.page_shift) {
      uint p_idx = j >> p.page_shift;
      if (p_idx != cached_page) {
        cached_page = p_idx;
        cached_page_base = page_addrs[p_idx];
      }
      ulong row_off = (ulong)(j & page_mask) * INK2_FP8_KV_ROW_BYTES;
      krow = (device const uchar *)(cached_page_base + p.k_slice_off) + row_off;
      vrow = (device const uchar *)(cached_page_base + p.v_slice_off) + row_off;
    } else {
      uint slot = p.ring_rows ? (j % p.ring_rows) : j;
      ulong row_off = (ulong)slot * INK2_FP8_KV_ROW_BYTES;
      krow = k_cache + row_off;
      vrow = v_cache + row_off;
    }
    float ksc = float(((device const half *)(krow + INK2_FP8_KV_SCALES_OFF))[kv_h]);
    float vsc = float(((device const half *)(vrow + INK2_FP8_KV_SCALES_OFF))[kv_h]);
    float4 kv = fp8x4(((device const uint *)(krow + kv_h * INK2_HEAD_DIM))[lane]);
    float4 vv = fp8x4(((device const uint *)(vrow + kv_h * INK2_HEAD_DIM))[lane]);
    if (no_rel) {
#pragma unroll
      for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
        if (ri < nr) {
          float s = simd_sum(dot(qv[ri], kv) * ksc);
          float mn = max(m_run[ri], s);
          float a = m_run[ri] == -INFINITY ? 0.0f : exp2(m_run[ri] - mn);
          float b = exp2(s - mn);
          o_run[ri] = o_run[ri] * a + vv * (b * vsc);
          l_run[ri] = l_run[ri] * a + b;
          m_run[ri] = mn;
        }
      }
    } else if (all_visible) {
#pragma unroll
      for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
        if (ri < nr) {
          uint dist = (first_pos + ri) - j;
          float pw = (dist < INK2_REL_EXTENT && lane < INK2_D_REL)
                         ? bf16f(rel_proj_t[(ulong)dist * INK2_D_REL + lane])
                         : 0.0f;
          float s = simd_sum(dot(qv[ri], kv) * ksc + r_rel[ri] * pw);
          float mn = max(m_run[ri], s);
          float a = m_run[ri] == -INFINITY ? 0.0f : exp2(m_run[ri] - mn);
          float b = exp2(s - mn);
          o_run[ri] = o_run[ri] * a + vv * (b * vsc);
          l_run[ri] = l_run[ri] * a + b;
          m_run[ri] = mn;
        }
      }
    } else {
#pragma unroll
      for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
        if (ri < nr) {
          uint qpos = first_pos + ri;
          if (j <= qpos && (!p.window || j + p.window > qpos)) {
            uint dist = qpos - j;
            float pw = (dist < INK2_REL_EXTENT && lane < INK2_D_REL)
                           ? bf16f(rel_proj_t[(ulong)dist * INK2_D_REL + lane])
                           : 0.0f;
            float s = simd_sum(dot(qv[ri], kv) * ksc + r_rel[ri] * pw);
            float mn = max(m_run[ri], s);
            float a = m_run[ri] == -INFINITY ? 0.0f : exp2(m_run[ri] - mn);
            float b = exp2(s - mn);
            o_run[ri] = o_run[ri] * a + vv * (b * vsc);
            l_run[ri] = l_run[ri] * a + b;
            m_run[ri] = mn;
          }
        }
      }
    }
  }

  threadgroup float sg_m[INK2_ATTEND_MULTI_ROWS][INK2_DECODE_SGS];
  threadgroup float sg_l[INK2_ATTEND_MULTI_ROWS][INK2_DECODE_SGS];
  threadgroup float4 sg_o[INK2_ATTEND_MULTI_ROWS][INK2_DECODE_SGS][INK2_SIMD];
  for (uint ri = 0u; ri < INK2_ATTEND_MULTI_ROWS; ri++) {
    if (lane == 0u) sg_m[ri][sg] = m_run[ri], sg_l[ri][sg] = l_run[ri];
    sg_o[ri][sg][lane] = o_run[ri];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < nr) {
    uint ri = sg;
    float m_all = max(max(sg_m[ri][0], sg_m[ri][1]), max(sg_m[ri][2], sg_m[ri][3]));
    float l_all = 0.0f;
    float4 o_all = float4(0.0f);
    if (m_all > -INFINITY) {
      for (uint s = 0u; s < INK2_DECODE_SGS; s++) {
        if (sg_m[ri][s] == -INFINITY) continue;
        float w = exp2(sg_m[ri][s] - m_all);
        l_all += sg_l[ri][s] * w;
        o_all += sg_o[ri][s][lane] * w;
      }
    }
    device float *dst =
        part + (((ulong)(r0 + ri) * INK2_HEADS + h) * p.part_stride + part_idx) *
                   INK2_PART_FLOATS;
    if (lane == 0u) dst[0] = (m_all > -INFINITY) ? (m_all * M_LN2_F) : -INFINITY, dst[1] = l_all;
    ((device float4 *)(dst + 2))[lane] = o_all;
  }
}

// Routes one 4-row or 64-col block of packed [wq; gate_attn; wr; sink_proj] to
// its destination buffer, local offset, output row stride, and segment limit.
inline device float *ink2_qgrs_select(uint row, device float *yq, device float *yg,
                                      device float *yr, device float *ys,
                                      thread uint &local_row, thread uint &ldy,
                                      thread uint &limit) {
  if (row < INK2_QGRS_Q_END) {
    local_row = row, ldy = INK2_Q_DIM, limit = INK2_Q_DIM;
    return yq;
  } else if (row < INK2_QGRS_G_END) {
    local_row = row - INK2_QGRS_Q_END, ldy = INK2_Q_DIM, limit = INK2_Q_DIM;
    return yg;
  } else if (row < INK2_QGRS_R_END) {
    local_row = row - INK2_QGRS_G_END, ldy = INK2_R_DIM, limit = INK2_R_DIM;
    return yr;
  } else {
    local_row = row - INK2_QGRS_R_END, ldy = INK2_HEADS, limit = INK2_HEADS;
    return ys;
  }
}

// Single-row packed BF16 projection for [wq; gate_attn; wr; sink_proj] (6552 x
// 2304 -> q_raw, gate, r_raw, sink), BF16-rounded.
// Grid: (ceil(6552 / 32), 1, 1), TG: (256, 1, 1).
kernel void ink2_qgrs_mv(device const ushort *w [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device float *yq [[buffer(2)]],
                         device float *yg [[buffer(3)]],
                         device float *yr [[buffer(4)]],
                         device float *ys [[buffer(5)]],
                         constant uint &k [[buffer(6)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint row = (tg * INK2_MV_SGS + sg) * INK2_MV_ROWS;
  if (row >= INK2_QGRS_TOTAL) return;
  uint chunks = k / 8u;
  device const uint4 *wr = (device const uint4 *)(w + (ulong)row * k);
  device const float4 *xr = (device const float4 *)x;
  float4 acc = 0.0f;
  for (uint c = lane; c < chunks; c += INK2_SIMD) {
    uint4 q[4];
#pragma unroll
    for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
    float4 x0 = xr[2u * c], x1 = xr[2u * c + 1u];
#pragma unroll
    for (uint r = 0u; r < 4u; r++) {
      float4 d = bf16x4(q[r].xy) * x0 + bf16x4(q[r].zw) * x1;
      acc[r] += d.x + d.y + d.z + d.w;
    }
  }
  acc = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
  if (lane < 4u) {
    uint lrow, ldy, lim;
    device float *dst = ink2_qgrs_select(row, yq, yg, yr, ys, lrow, ldy, lim);
    if (lrow + lane < lim) dst[lrow + lane] = bf(acc[lane]);
  }
}

// Multi-row (2..8) packed BF16 projection for [wq; gate_attn; wr; sink_proj].
// Grid: (ceil(6552 / 32), 1, 1), TG: (256, 1, 1).
kernel void ink2_qgrs_mvm(device const ushort *w [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device float *yq [[buffer(2)]],
                          device float *yg [[buffer(3)]],
                          device float *yr [[buffer(4)]],
                          device float *ys [[buffer(5)]],
                          constant uint2 &mk [[buffer(6)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  uint m = mk.x, k = mk.y;
  uint row = (tg * INK2_MV_SGS + sg) * INK2_MV_ROWS;
  if (row >= INK2_QGRS_TOTAL) return;
  uint chunks = k / 8u;
  device const uint4 *wr = (device const uint4 *)(w + (ulong)row * k);
  uint lrow, ldy, lim;
  device float *dst = ink2_qgrs_select(row, yq, yg, yr, ys, lrow, ldy, lim);

#define INK2_QGRS_EMIT(j, av)                                                          \
  {                                                                                    \
    float4 s = float4(simd_sum(av.x), simd_sum(av.y), simd_sum(av.z), simd_sum(av.w)); \
    if (lane < 4u && lrow + lane < lim) dst[(ulong)(j) * ldy + lrow + lane] = bf(s[lane]); \
  }

  device const float4 *xr0 = (device const float4 *)x;
  device const float4 *xr1 = (device const float4 *)(x + k);
  device const float4 *xr2 = (device const float4 *)(x + 2ul * k);
  device const float4 *xr3 = (device const float4 *)(x + 3ul * k);
  if (m <= 4u) {
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint c = lane; c < chunks; c += INK2_SIMD) {
      uint4 q[4];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
      float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
      float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
      float4 x20 = (m > 2u) ? xr2[2u * c] : float4(0);
      float4 x21 = (m > 2u) ? xr2[2u * c + 1u] : float4(0);
      float4 x30 = (m > 3u) ? xr3[2u * c] : float4(0);
      float4 x31 = (m > 3u) ? xr3[2u * c + 1u] : float4(0);
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
        float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
        float4 d0 = w0 * x00 + w1v * x01;
        a0[r] += d0.x + d0.y + d0.z + d0.w;
        float4 d1 = w0 * x10 + w1v * x11;
        a1[r] += d1.x + d1.y + d1.z + d1.w;
        if (m > 2u) {
          float4 d2 = w0 * x20 + w1v * x21;
          a2[r] += d2.x + d2.y + d2.z + d2.w;
        }
        if (m > 3u) {
          float4 d3 = w0 * x30 + w1v * x31;
          a3[r] += d3.x + d3.y + d3.z + d3.w;
        }
      }
    }
    INK2_QGRS_EMIT(0u, a0);
    INK2_QGRS_EMIT(1u, a1);
    if (m > 2u) INK2_QGRS_EMIT(2u, a2);
    if (m > 3u) INK2_QGRS_EMIT(3u, a3);
    return;
  }

  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  device const float4 *xr4 = (device const float4 *)(x + 4ul * k);
  device const float4 *xr5 = (device const float4 *)(x + 5ul * k);
  device const float4 *xr6 = (device const float4 *)(x + 6ul * k);
  device const float4 *xr7 = (device const float4 *)(x + 7ul * k);
  for (uint c = lane; c < chunks; c += INK2_SIMD) {
    uint4 q[4];
#pragma unroll
    for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
    float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
    float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
    float4 x20 = xr2[2u * c], x21 = xr2[2u * c + 1u];
    float4 x30 = xr3[2u * c], x31 = xr3[2u * c + 1u];
#pragma unroll
    for (uint r = 0u; r < 4u; r++) {
      float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
      float4 d0 = w0 * x00 + w1v * x01;
      a0[r] += d0.x + d0.y + d0.z + d0.w;
      float4 d1 = w0 * x10 + w1v * x11;
      a1[r] += d1.x + d1.y + d1.z + d1.w;
      float4 d2 = w0 * x20 + w1v * x21;
      a2[r] += d2.x + d2.y + d2.z + d2.w;
      float4 d3 = w0 * x30 + w1v * x31;
      a3[r] += d3.x + d3.y + d3.z + d3.w;
    }
    float4 x40 = xr4[2u * c], x41 = xr4[2u * c + 1u];
    float4 x50 = (m > 5u) ? xr5[2u * c] : float4(0);
    float4 x51 = (m > 5u) ? xr5[2u * c + 1u] : float4(0);
    float4 x60 = (m > 6u) ? xr6[2u * c] : float4(0);
    float4 x61 = (m > 6u) ? xr6[2u * c + 1u] : float4(0);
    float4 x70 = (m > 7u) ? xr7[2u * c] : float4(0);
    float4 x71 = (m > 7u) ? xr7[2u * c + 1u] : float4(0);
#pragma unroll
    for (uint r = 0u; r < 4u; r++) {
      float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
      float4 d4 = w0 * x40 + w1v * x41;
      a4[r] += d4.x + d4.y + d4.z + d4.w;
      if (m > 5u) {
        float4 d5 = w0 * x50 + w1v * x51;
        a5[r] += d5.x + d5.y + d5.z + d5.w;
      }
      if (m > 6u) {
        float4 d6 = w0 * x60 + w1v * x61;
        a6[r] += d6.x + d6.y + d6.z + d6.w;
      }
      if (m > 7u) {
        float4 d7 = w0 * x70 + w1v * x71;
        a7[r] += d7.x + d7.y + d7.z + d7.w;
      }
    }
  }
  INK2_QGRS_EMIT(0u, a0);
  INK2_QGRS_EMIT(1u, a1);
  INK2_QGRS_EMIT(2u, a2);
  INK2_QGRS_EMIT(3u, a3);
  INK2_QGRS_EMIT(4u, a4);
  if (m > 5u) INK2_QGRS_EMIT(5u, a5);
  if (m > 6u) INK2_QGRS_EMIT(6u, a6);
  if (m > 7u) INK2_QGRS_EMIT(7u, a7);
#undef INK2_QGRS_EMIT
}

// Tiled MPP BF16 projection for packed [wq; gate_attn; wr; sink_proj] (6552 x
// 2304) during prefill and verify with m > 8.
// Grid: (ceil(6552 / 64) * ceil(m / 64), 1, 1), TG: (128, 1, 1).
kernel void ink2_qgrs_mm(device const bfloat *w [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device float *yq [[buffer(2)]],
                         device float *yg [[buffer(3)]],
                         device float *yr [[buffer(4)]],
                         device float *ys [[buffer(5)]],
                         constant uint2 &mk [[buffer(6)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
  uint m = mk.x, k = mk.y;
  threadgroup bfloat xs[MM_BF16_TILE_M * MM_BF16_TILE_K];
  constexpr auto desc = matmul2d_descriptor(
      MM_BF16_TILE_M, MM_BF16_TILE_N, MM_BF16_TILE_K, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  uint tiles_m = (m + MM_BF16_TILE_M - 1u) / MM_BF16_TILE_M;
  uint tiles_n = (INK2_QGRS_TOTAL + MM_BF16_TILE_N - 1u) / MM_BF16_TILE_N;
  uint group_tiles = tiles_m * MM_BF16_SWIZZLE_N;
  uint g = tg / group_tiles;
  uint rem = tg - g * group_tiles;
  uint gn0 = g * MM_BF16_SWIZZLE_N;
  uint gwidth = min(MM_BF16_SWIZZLE_N, tiles_n - gn0);
  uint tn = gn0 + (rem % gwidth);
  uint tm = rem / gwidth;
  uint m0 = tm * MM_BF16_TILE_M, n0 = tn * MM_BF16_TILE_N;

  tensor<threadgroup bfloat, extents<int32_t, MM_BF16_TILE_K, MM_BF16_TILE_M>, tensor_inline> tx(
      xs, extents<int32_t, MM_BF16_TILE_K, MM_BF16_TILE_M>());
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      (device bfloat *)w, dextents<int32_t, 2>(k, INK2_QGRS_TOTAL));
  auto c = op.get_destination_cooperative_tensor<decltype(tx), decltype(tw.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  X8 xc = x_load(x, m0, m, k, 0, t);
  for (uint k0 = 0u; k0 < k; k0 += MM_BF16_TILE_K) {
    x_store(xs, xc, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + MM_BF16_TILE_K < k) xc = x_load(x, m0, m, k, k0 + MM_BF16_TILE_K, t);
    auto wb = tw.slice(k0, n0);
    op.run(tx, wb, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint col0, ldy, lim;
  device float *dst = ink2_qgrs_select(n0, yq, yg, yr, ys, col0, ldy, lim);
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = col0 + at[0], row = m0 + at[1];
      if (row < m && col < lim) dst[(ulong)row * ldy + col] = bf(c[i]);
    }
}

// 2-stream BF16 projection with distinct inputs (wk @ k_in -> k_raw and wv @
// v_in -> v_raw) on message-passing sliding visits for m = 1..8 with split = 2.
// Grid: (ceil(1024 / 16), 2, 1), TG: (256, 1, 1).
kernel void ink2_kv_dual_mvm(device const ushort *wk [[buffer(0)]],
                             device const ushort *wv [[buffer(1)]],
                             device const float *xk [[buffer(2)]],
                             device const float *xv [[buffer(3)]],
                             device float *yk [[buffer(4)]],
                             device float *yv [[buffer(5)]],
                             constant MVM &p [[buffer(6)]],
                             uint2 g [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[8][8];
  device const ushort *w = (g.y == 0u) ? wk : wv;
  device const float *x = (g.y == 0u) ? xk : xv;
  device float *y = (g.y == 0u) ? yk : yv;
  uint row = (g.x * (8u / p.mv.split) + sg / p.mv.split) * 4u;
  uint chunks = p.mv.k / 8u;
  uint c_start = (sg % p.mv.split) * 32u + lane;
  uint c_step = 32u * p.mv.split;
  device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.mv.k);

  if (p.m == 1u) {
    float4 a0 = 0;
    if (row < p.mv.n) {
      device const float4 *xr = (device const float4 *)x;
      for (uint c = c_start; c < chunks; c += c_step) {
        uint4 q[4];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
        float4 x0 = xr[2u * c], x1 = xr[2u * c + 1u];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) {
          float4 d = bf16x4(q[r].xy) * x0 + bf16x4(q[r].zw) * x1;
          a0[r] += d.x + d.y + d.z + d.w;
        }
      }
    }
    mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
    if (p.mv.split > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg % p.mv.split) return;
    }
    mvm_emit_row(a0, 0u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    return;
  }

  device const float4 *xr0 = (device const float4 *)x;
  device const float4 *xr1 = (device const float4 *)(x + p.lda);
  device const float4 *xr2 = (device const float4 *)(x + 2ul * p.lda);
  device const float4 *xr3 = (device const float4 *)(x + 3ul * p.lda);
  if (p.m <= 4u) {
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (row < p.mv.n) {
      for (uint c = c_start; c < chunks; c += c_step) {
        uint4 q[4];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
        float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
        float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
        float4 x20 = (p.m > 2u) ? xr2[2u * c] : float4(0);
        float4 x21 = (p.m > 2u) ? xr2[2u * c + 1u] : float4(0);
        float4 x30 = (p.m > 3u) ? xr3[2u * c] : float4(0);
        float4 x31 = (p.m > 3u) ? xr3[2u * c + 1u] : float4(0);
#pragma unroll
        for (uint r = 0u; r < 4u; r++) {
          float4 w0v = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
          float4 d0 = w0v * x00 + w1v * x01;
          a0[r] += d0.x + d0.y + d0.z + d0.w;
          float4 d1 = w0v * x10 + w1v * x11;
          a1[r] += d1.x + d1.y + d1.z + d1.w;
          if (p.m > 2u) {
            float4 d2 = w0v * x20 + w1v * x21;
            a2[r] += d2.x + d2.y + d2.z + d2.w;
          }
          if (p.m > 3u) {
            float4 d3 = w0v * x30 + w1v * x31;
            a3[r] += d3.x + d3.y + d3.z + d3.w;
          }
        }
      }
    }
    mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
    mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
    if (p.m > 2u) mvm_reduce_row(a2, 2u, part, p.mv.split, sg, lane);
    if (p.m > 3u) mvm_reduce_row(a3, 3u, part, p.mv.split, sg, lane);
    if (p.mv.split > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg % p.mv.split) return;
    }
    mvm_emit_row(a0, 0u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    mvm_emit_row(a1, 1u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    if (p.m > 2u) mvm_emit_row(a2, 2u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    if (p.m > 3u) mvm_emit_row(a3, 3u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
    return;
  }

  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  if (row < p.mv.n) {
    device const float4 *xr4 = (device const float4 *)(x + 4ul * p.lda);
    device const float4 *xr5 = (device const float4 *)(x + 5ul * p.lda);
    device const float4 *xr6 = (device const float4 *)(x + 6ul * p.lda);
    device const float4 *xr7 = (device const float4 *)(x + 7ul * p.lda);
    for (uint c = c_start; c < chunks; c += c_step) {
      uint4 q[4];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
      float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
      float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
      float4 x20 = xr2[2u * c], x21 = xr2[2u * c + 1u];
      float4 x30 = xr3[2u * c], x31 = xr3[2u * c + 1u];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
        float4 w0v = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
        float4 d0 = w0v * x00 + w1v * x01;
        a0[r] += d0.x + d0.y + d0.z + d0.w;
        float4 d1 = w0v * x10 + w1v * x11;
        a1[r] += d1.x + d1.y + d1.z + d1.w;
        float4 d2 = w0v * x20 + w1v * x21;
        a2[r] += d2.x + d2.y + d2.z + d2.w;
        float4 d3 = w0v * x30 + w1v * x31;
        a3[r] += d3.x + d3.y + d3.z + d3.w;
      }
      float4 x40 = xr4[2u * c], x41 = xr4[2u * c + 1u];
      float4 x50 = (p.m > 5u) ? xr5[2u * c] : float4(0);
      float4 x51 = (p.m > 5u) ? xr5[2u * c + 1u] : float4(0);
      float4 x60 = (p.m > 6u) ? xr6[2u * c] : float4(0);
      float4 x61 = (p.m > 6u) ? xr6[2u * c + 1u] : float4(0);
      float4 x70 = (p.m > 7u) ? xr7[2u * c] : float4(0);
      float4 x71 = (p.m > 7u) ? xr7[2u * c + 1u] : float4(0);
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
        float4 w0v = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
        float4 d4 = w0v * x40 + w1v * x41;
        a4[r] += d4.x + d4.y + d4.z + d4.w;
        if (p.m > 5u) {
          float4 d5 = w0v * x50 + w1v * x51;
          a5[r] += d5.x + d5.y + d5.z + d5.w;
        }
        if (p.m > 6u) {
          float4 d6 = w0v * x60 + w1v * x61;
          a6[r] += d6.x + d6.y + d6.z + d6.w;
        }
        if (p.m > 7u) {
          float4 d7 = w0v * x70 + w1v * x71;
          a7[r] += d7.x + d7.y + d7.z + d7.w;
        }
      }
    }
  }
  mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a2, 2u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a3, 3u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a4, 4u, part, p.mv.split, sg, lane);
  if (p.m > 5u) mvm_reduce_row(a5, 5u, part, p.mv.split, sg, lane);
  if (p.m > 6u) mvm_reduce_row(a6, 6u, part, p.mv.split, sg, lane);
  if (p.m > 7u) mvm_reduce_row(a7, 7u, part, p.mv.split, sg, lane);
  if (p.mv.split > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % p.mv.split) return;
  }
  mvm_emit_row(a0, 0u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  mvm_emit_row(a1, 1u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  mvm_emit_row(a2, 2u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  mvm_emit_row(a3, 3u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  mvm_emit_row(a4, 4u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  if (p.m > 5u) mvm_emit_row(a5, 5u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  if (p.m > 6u) mvm_emit_row(a6, 6u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
  if (p.m > 7u) mvm_emit_row(a7, 7u, part, y, p, p.mv.n, p.ldy, row, sg, lane);
}

// Packed global [wk; k_sconv_proj] or [wv; v_sconv_proj] (1056 x 2304) for
// m = 1..8 with split = 2 -> 66 fully-occupied threadgroups.
// Grid: (ceil(1056 / 16), 1, 1), TG: (256, 1, 1).
kernel void ink2_kv_dyn_mvm(device const ushort *w [[buffer(0)]],
                            device const float *x [[buffer(1)]],
                            device float *y_kv [[buffer(2)]],
                            device float *y_dyn [[buffer(3)]],
                            constant MVM &p [[buffer(4)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[8][8];
  uint row = (tg * (8u / p.mv.split) + sg / p.mv.split) * 4u;
  uint chunks = p.mv.k / 8u;
  uint c_start = (sg % p.mv.split) * 32u + lane;
  uint c_step = 32u * p.mv.split;
  device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.mv.k);
  bool is_dyn = (row >= INK2_KV_DIM);
  device float *y = is_dyn ? y_dyn : y_kv;
  uint lrow = is_dyn ? (row - INK2_KV_DIM) : row;
  uint ldy = is_dyn ? INK2_SCONV_DYN_DIM : INK2_KV_DIM;
  uint lim = ldy;

  if (p.m == 1u) {
    float4 a0 = 0;
    if (row < INK2_KV_DYN_TOTAL) {
      device const float4 *xr = (device const float4 *)x;
      for (uint c = c_start; c < chunks; c += c_step) {
        uint4 q[4];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
        float4 x0 = xr[2u * c], x1 = xr[2u * c + 1u];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) {
          float4 d = bf16x4(q[r].xy) * x0 + bf16x4(q[r].zw) * x1;
          a0[r] += d.x + d.y + d.z + d.w;
        }
      }
    }
    mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
    if (p.mv.split > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg % p.mv.split) return;
    }
    mvm_emit_row(a0, 0u, part, y, p, lim, ldy, lrow, sg, lane);
    return;
  }

  device const float4 *xr0 = (device const float4 *)x;
  device const float4 *xr1 = (device const float4 *)(x + p.lda);
  device const float4 *xr2 = (device const float4 *)(x + 2ul * p.lda);
  device const float4 *xr3 = (device const float4 *)(x + 3ul * p.lda);
  if (p.m <= 4u) {
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (row < INK2_KV_DYN_TOTAL) {
      for (uint c = c_start; c < chunks; c += c_step) {
        uint4 q[4];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
        float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
        float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
        float4 x20 = (p.m > 2u) ? xr2[2u * c] : float4(0);
        float4 x21 = (p.m > 2u) ? xr2[2u * c + 1u] : float4(0);
        float4 x30 = (p.m > 3u) ? xr3[2u * c] : float4(0);
        float4 x31 = (p.m > 3u) ? xr3[2u * c + 1u] : float4(0);
#pragma unroll
        for (uint r = 0u; r < 4u; r++) {
          float4 w0v = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
          float4 d0 = w0v * x00 + w1v * x01;
          a0[r] += d0.x + d0.y + d0.z + d0.w;
          float4 d1 = w0v * x10 + w1v * x11;
          a1[r] += d1.x + d1.y + d1.z + d1.w;
          if (p.m > 2u) {
            float4 d2 = w0v * x20 + w1v * x21;
            a2[r] += d2.x + d2.y + d2.z + d2.w;
          }
          if (p.m > 3u) {
            float4 d3 = w0v * x30 + w1v * x31;
            a3[r] += d3.x + d3.y + d3.z + d3.w;
          }
        }
      }
    }
    mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
    mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
    if (p.m > 2u) mvm_reduce_row(a2, 2u, part, p.mv.split, sg, lane);
    if (p.m > 3u) mvm_reduce_row(a3, 3u, part, p.mv.split, sg, lane);
    if (p.mv.split > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg % p.mv.split) return;
    }
    mvm_emit_row(a0, 0u, part, y, p, lim, ldy, lrow, sg, lane);
    mvm_emit_row(a1, 1u, part, y, p, lim, ldy, lrow, sg, lane);
    if (p.m > 2u) mvm_emit_row(a2, 2u, part, y, p, lim, ldy, lrow, sg, lane);
    if (p.m > 3u) mvm_emit_row(a3, 3u, part, y, p, lim, ldy, lrow, sg, lane);
    return;
  }

  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  if (row < INK2_KV_DYN_TOTAL) {
    device const float4 *xr4 = (device const float4 *)(x + 4ul * p.lda);
    device const float4 *xr5 = (device const float4 *)(x + 5ul * p.lda);
    device const float4 *xr6 = (device const float4 *)(x + 6ul * p.lda);
    device const float4 *xr7 = (device const float4 *)(x + 7ul * p.lda);
    for (uint c = c_start; c < chunks; c += c_step) {
      uint4 q[4];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
      float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
      float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
      float4 x20 = xr2[2u * c], x21 = xr2[2u * c + 1u];
      float4 x30 = xr3[2u * c], x31 = xr3[2u * c + 1u];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
        float4 w0v = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
        float4 d0 = w0v * x00 + w1v * x01;
        a0[r] += d0.x + d0.y + d0.z + d0.w;
        float4 d1 = w0v * x10 + w1v * x11;
        a1[r] += d1.x + d1.y + d1.z + d1.w;
        float4 d2 = w0v * x20 + w1v * x21;
        a2[r] += d2.x + d2.y + d2.z + d2.w;
        float4 d3 = w0v * x30 + w1v * x31;
        a3[r] += d3.x + d3.y + d3.z + d3.w;
      }
      float4 x40 = xr4[2u * c], x41 = xr4[2u * c + 1u];
      float4 x50 = (p.m > 5u) ? xr5[2u * c] : float4(0);
      float4 x51 = (p.m > 5u) ? xr5[2u * c + 1u] : float4(0);
      float4 x60 = (p.m > 6u) ? xr6[2u * c] : float4(0);
      float4 x61 = (p.m > 6u) ? xr6[2u * c + 1u] : float4(0);
      float4 x70 = (p.m > 7u) ? xr7[2u * c] : float4(0);
      float4 x71 = (p.m > 7u) ? xr7[2u * c + 1u] : float4(0);
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
        float4 w0v = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
        float4 d4 = w0v * x40 + w1v * x41;
        a4[r] += d4.x + d4.y + d4.z + d4.w;
        if (p.m > 5u) {
          float4 d5 = w0v * x50 + w1v * x51;
          a5[r] += d5.x + d5.y + d5.z + d5.w;
        }
        if (p.m > 6u) {
          float4 d6 = w0v * x60 + w1v * x61;
          a6[r] += d6.x + d6.y + d6.z + d6.w;
        }
        if (p.m > 7u) {
          float4 d7 = w0v * x70 + w1v * x71;
          a7[r] += d7.x + d7.y + d7.z + d7.w;
        }
      }
    }
  }
  mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a2, 2u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a3, 3u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a4, 4u, part, p.mv.split, sg, lane);
  if (p.m > 5u) mvm_reduce_row(a5, 5u, part, p.mv.split, sg, lane);
  if (p.m > 6u) mvm_reduce_row(a6, 6u, part, p.mv.split, sg, lane);
  if (p.m > 7u) mvm_reduce_row(a7, 7u, part, p.mv.split, sg, lane);
  if (p.mv.split > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % p.mv.split) return;
  }
  mvm_emit_row(a0, 0u, part, y, p, lim, ldy, lrow, sg, lane);
  mvm_emit_row(a1, 1u, part, y, p, lim, ldy, lrow, sg, lane);
  mvm_emit_row(a2, 2u, part, y, p, lim, ldy, lrow, sg, lane);
  mvm_emit_row(a3, 3u, part, y, p, lim, ldy, lrow, sg, lane);
  mvm_emit_row(a4, 4u, part, y, p, lim, ldy, lrow, sg, lane);
  if (p.m > 5u) mvm_emit_row(a5, 5u, part, y, p, lim, ldy, lrow, sg, lane);
  if (p.m > 6u) mvm_emit_row(a6, 6u, part, y, p, lim, ldy, lrow, sg, lane);
  if (p.m > 7u) mvm_emit_row(a7, 7u, part, y, p, lim, ldy, lrow, sg, lane);
}

// Tiled MPP BF16 projection for packed global [wk; k_sconv_proj] or [wv;
// v_sconv_proj] (1056 x 2304) during prefill and verify with m > 8.
// Grid: (ceil(1056 / 64) * ceil(m / 64), 1, 1), TG: (128, 1, 1).
kernel void ink2_kv_dyn_mm(device const bfloat *w [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device float *y_kv [[buffer(2)]],
                           device float *y_dyn [[buffer(3)]],
                           constant uint2 &mk [[buffer(4)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]]) {
  uint m = mk.x, k = mk.y;
  threadgroup bfloat xs[MM_BF16_TILE_M * MM_BF16_TILE_K];
  constexpr auto desc = matmul2d_descriptor(
      MM_BF16_TILE_M, MM_BF16_TILE_N, MM_BF16_TILE_K, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  uint tiles_m = (m + MM_BF16_TILE_M - 1u) / MM_BF16_TILE_M;
  uint tiles_n = (INK2_KV_DYN_TOTAL + MM_BF16_TILE_N - 1u) / MM_BF16_TILE_N;
  uint group_tiles = tiles_m * MM_BF16_SWIZZLE_N;
  uint g = tg / group_tiles;
  uint rem = tg - g * group_tiles;
  uint gn0 = g * MM_BF16_SWIZZLE_N;
  uint gwidth = min(MM_BF16_SWIZZLE_N, tiles_n - gn0);
  uint tn = gn0 + (rem % gwidth);
  uint tm = rem / gwidth;
  uint m0 = tm * MM_BF16_TILE_M, n0 = tn * MM_BF16_TILE_N;

  tensor<threadgroup bfloat, extents<int32_t, MM_BF16_TILE_K, MM_BF16_TILE_M>, tensor_inline> tx(
      xs, extents<int32_t, MM_BF16_TILE_K, MM_BF16_TILE_M>());
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      (device bfloat *)w, dextents<int32_t, 2>(k, INK2_KV_DYN_TOTAL));
  auto c = op.get_destination_cooperative_tensor<decltype(tx), decltype(tw.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  X8 xc = x_load(x, m0, m, k, 0, t);
  for (uint k0 = 0u; k0 < k; k0 += MM_BF16_TILE_K) {
    x_store(xs, xc, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + MM_BF16_TILE_K < k) xc = x_load(x, m0, m, k, k0 + MM_BF16_TILE_K, t);
    auto wb = tw.slice(k0, n0);
    op.run(tx, wb, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  bool is_dyn = (n0 >= INK2_KV_DIM);
  device float *dst = is_dyn ? y_dyn : y_kv;
  uint col0 = is_dyn ? (n0 - INK2_KV_DIM) : n0;
  uint ldy = is_dyn ? INK2_SCONV_DYN_DIM : INK2_KV_DIM;
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = col0 + at[0], row = m0 + at[1];
      if (row < m && col < ldy) dst[(ulong)row * ldy + col] = bf(c[i]);
    }
}

// Parameters for ink2_moe_group_indirect.
struct Ink2MoeGroupIndParam {
  uint rows, topk, gx13_mv, gx2_mv, gx13_mm, gx2_mm, gx_gather;
};

// Groups up to 16 tokens' routed (token, expert) pairs on GPU into compacted
// mv_tiles (count <= 8) and mm_tiles (count > 8), and writes exact indirect
// dispatch threadgroup counts into `indirect` (5 triplets of 3 uints).
// Grid: 1 threadgroup of 128 threads (one thread per expert 0..127).
kernel void ink2_moe_group_indirect(device const uint *route_ids [[buffer(0)]],
                                    device const float *route_w [[buffer(1)]],
                                    device int *ptok [[buffer(2)]],
                                    device float *pw [[buffer(3)]],
                                    device int *tp [[buffer(4)]],
                                    device Ink2MoeTile *mv_tiles [[buffer(5)]],
                                    device Ink2MoeTile *mm_tiles [[buffer(6)]],
                                    device uint *indirect [[buffer(7)]],
                                    constant Ink2MoeGroupIndParam &p [[buffer(8)]],
                                    uint t [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_pairs[INK2_ROUTE_SGS];
  threadgroup uint sg_mv[INK2_ROUTE_SGS];
  threadgroup uint sg_mm[INK2_ROUTE_SGS];
  uint npairs = p.rows * p.topk;
  uint cnt = 0u;
  for (uint i = 0u; i < npairs; i++) {
    if (route_ids[i] == t) cnt++;
  }
  uint p_in_sg = simd_prefix_exclusive_sum(cnt);
  uint p_sg_tot = simd_sum(cnt);
  uint is_mv = (cnt > 0u && cnt <= INK2_MV_MAX_M) ? 1u : 0u;
  uint is_mm = (cnt > INK2_MV_MAX_M) ? 1u : 0u;
  uint mv_in_sg = simd_prefix_exclusive_sum(is_mv);
  uint mv_sg_tot = simd_sum(is_mv);
  uint mm_in_sg = simd_prefix_exclusive_sum(is_mm);
  uint mm_sg_tot = simd_sum(is_mm);
  if (lane == 0u) {
    sg_pairs[sg] = p_sg_tot;
    sg_mv[sg] = mv_sg_tot;
    sg_mm[sg] = mm_sg_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint p_base = 0u, mv_base = 0u, mm_base = 0u, tot_mv = 0u, tot_mm = 0u;
  for (uint g = 0u; g < INK2_ROUTE_SGS; g++) {
    if (g < sg) {
      p_base += sg_pairs[g];
      mv_base += sg_mv[g];
      mm_base += sg_mm[g];
    }
    tot_mv += sg_mv[g];
    tot_mm += sg_mm[g];
  }
  if (cnt > 0u) {
    uint start = p_base + p_in_sg;
    if (is_mv)
      mv_tiles[mv_base + mv_in_sg] = Ink2MoeTile{t, start, cnt, 0u};
    else
      mm_tiles[mm_base + mm_in_sg] = Ink2MoeTile{t, start, cnt, 0u};
    uint out = start;
    for (uint i = 0u; i < npairs; i++) {
      if (route_ids[i] == t) {
        ptok[out] = int(i / p.topk);
        pw[out] = route_w[i];
        tp[i] = int(out);
        out++;
      }
    }
  }
  if (t == 0u) {
    // 0: up_mv, 1: dn_mv, 2: gather, 3: up_mm, 4: dn_mm.
    indirect[0] = tot_mv ? p.gx13_mv : 0u;
    indirect[1] = tot_mv;
    indirect[2] = tot_mv ? 1u : 0u;
    indirect[3] = tot_mv ? p.gx2_mv : 0u;
    indirect[4] = tot_mv;
    indirect[5] = tot_mv ? 1u : 0u;
    indirect[6] = tot_mm ? p.gx_gather : 0u;
    indirect[7] = tot_mm ? npairs : 0u;
    indirect[8] = tot_mm ? 1u : 0u;
    indirect[9] = tot_mm ? p.gx13_mm : 0u;
    indirect[10] = tot_mm;
    indirect[11] = tot_mm ? 1u : 0u;
    indirect[12] = tot_mm ? p.gx2_mm : 0u;
    indirect[13] = tot_mm;
    indirect[14] = tot_mm ? 1u : 0u;
  }
}

// Fused top-k MoE combine + batched post-MLP static short convolution +
// BF16-rounded residual add for multi-request decode (batched == 1).
// Grid: x = ceil(dim / 64), y = rows. Threadgroup: 64 threads.
kernel void ink2_moe_combine_sconv_add_batched(device const float *y_pair [[buffer(0)]],
                                               device const int *tp [[buffer(1)]],
                                               device const Ink2SconvTarget *targets [[buffer(2)]],
                                               device const float *sconv_w [[buffer(3)]],
                                               device const float *residual [[buffer(4)]],
                                               device float *cur_out [[buffer(5)]],
                                               constant Ink2SconvParam &p [[buffer(6)]],
                                               uint2 i [[thread_position_in_grid]]) {
  uint c = i.x, r = i.y;
  if (c >= p.dim || r >= p.rows) return;
  float sum = 0.0f;
#pragma unroll
  for (uint k = 0u; k < INK2_TOPK; k++) {
    int pair = tp[(ulong)r * INK2_TOPK + k];
    sum += y_pair[(ulong)pair * p.dim + c];
  }
  float xt = bf(sum);
  device float *ring = targets[r].ring;
  uint pos = targets[r].pos;
  device const float *wc = sconv_w + (ulong)c * INK2_SCONV_K;
  float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
  for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
    if (pos >= lag)
      csum += wc[INK2_SCONV_K - 1u - lag] *
              ring[(ulong)((pos - lag) % p.ring_rows) * p.dim + c];
  }
  ring[(ulong)(pos % p.ring_rows) * p.dim + c] = xt;
  float sc = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
  ulong idx = (ulong)r * p.dim + c;
  cur_out[idx] = bf(residual[idx] + sc);
}

// Fused post-MLP static short convolution + BF16-rounded residual add for
// contiguous multi-row passes (verify and prefill). Updates ring in place
// whenever rows <= ring_rows - (INK2_SCONV_K - 1).
// Grid: x = ceil(dim / 64), y = rows. Threadgroup: 64 threads.
kernel void ink2_sconv_static_add(device const float *x [[buffer(0)]],
                                  device float *ring [[buffer(1)]],
                                  device const float *w [[buffer(2)]],
                                  device const float *residual [[buffer(3)]],
                                  device float *cur_out [[buffer(4)]],
                                  constant Ink2SconvParam &p [[buffer(5)]],
                                  uint2 i [[thread_position_in_grid]]) {
  uint c = i.x, r = i.y;
  if (c >= p.dim || r >= p.rows) return;
  uint pos = p.pos0 + r;
  device const float *wc = w + (ulong)c * INK2_SCONV_K;
  ulong idx = (ulong)r * p.dim + c;
  float xt = x[idx];
  float sum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
  for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
    if (pos < lag) continue;
    float v = r >= lag ? x[(ulong)(r - lag) * p.dim + c]
                       : ring[(ulong)((pos - lag) % p.ring_rows) * p.dim + c];
    sum += wc[INK2_SCONV_K - 1u - lag] * v;
  }
  if (p.rows <= p.ring_rows - (INK2_SCONV_K - 1u))
    ring[(ulong)(pos % p.ring_rows) * p.dim + c] = xt;
  float sc = bf((sum + xt) * INK2_SCONV_STATIC_SCALE);
  cur_out[idx] = bf(residual[idx] + sc);
}

// Fused batched static K/V short convolution + Q/K/V/R head prep + BF16 KV
// cache store for multi-request sliding visits (batched == 1).
// Grid: x = 64 heads, y = rows. Threadgroup: 128 threads.
kernel void ink2_sconv_qkvr_prep_batched(device const float *q_in [[buffer(0)]],
                                         device const float *k_raw [[buffer(1)]],
                                         device const float *v_raw [[buffer(2)]],
                                         device const float *r_in [[buffer(3)]],
                                         device const Ink2SconvTarget *k_tgt [[buffer(4)]],
                                         device const float *k_sconv_w [[buffer(5)]],
                                         device const Ink2SconvTarget *v_tgt [[buffer(6)]],
                                         device const float *v_sconv_w [[buffer(7)]],
                                         device const float *q_scale [[buffer(8)]],
                                         device const float *r_scale [[buffer(9)]],
                                         device bfloat *q_out [[buffer(10)]],
                                         device const Ink2KvTarget *kv_tgt [[buffer(11)]],
                                         device float *r_out [[buffer(12)]],
                                         constant Ink2QkvrParam &p [[buffer(13)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  uint head = tg.x, row = tg.y;
  if (row >= p.rows) return;
  uint pos = kv_tgt[row].pos;
  uint ring_rows = kv_tgt[row].ring_rows;
  uint slot = ring_rows ? (pos % ring_rows) : pos;

  if (head < INK2_HEADS) {
    uint h = head;
    float v = q_in[(ulong)row * INK2_Q_DIM + h * INK2_HEAD_DIM + t] *
              q_scale[h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = bf(v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f));
    q_out[((ulong)h * p.q_stride + row) * INK2_HEAD_DIM + t] = bfloat(clipped);
    return;
  }

  if (head < INK2_HEADS + INK2_KV_HEADS) {
    uint h = head - INK2_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    device float *k_ring = k_tgt[row].ring;
    device const float *wc = k_sconv_w + (ulong)c * INK2_SCONV_K;
    float xt = k_raw[(ulong)row * INK2_KV_DIM + c];
    float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
    for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
      if (pos >= lag)
        csum += wc[INK2_SCONV_K - 1u - lag] *
                k_ring[(ulong)((pos - lag) % INK2_SCONV_RING) * INK2_KV_DIM + c];
    }
    k_ring[(ulong)(pos % INK2_SCONV_RING) * INK2_KV_DIM + c] = xt;
    float v = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f);
    kv_tgt[row].k[(ulong)slot * INK2_KV_DIM + c] = bfloat(bf(clipped));
    return;
  }

  if (head < INK2_HEADS + 2u * INK2_KV_HEADS) {
    uint h = head - INK2_HEADS - INK2_KV_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    device float *v_ring = v_tgt[row].ring;
    device const float *wc = v_sconv_w + (ulong)c * INK2_SCONV_K;
    float xt = v_raw[(ulong)row * INK2_KV_DIM + c];
    float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
    for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
      if (pos >= lag)
        csum += wc[INK2_SCONV_K - 1u - lag] *
                v_ring[(ulong)((pos - lag) % INK2_SCONV_RING) * INK2_KV_DIM + c];
    }
    v_ring[(ulong)(pos % INK2_SCONV_RING) * INK2_KV_DIM + c] = xt;
    float v = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
    float inv = rsqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM) / float(INK2_HEAD_DIM) + INK2_RMS_EPS);
    kv_tgt[row].v[(ulong)slot * INK2_KV_DIM + c] = bfloat(bf(v * inv));
    return;
  }

  uint h = head - INK2_HEADS - 2u * INK2_KV_HEADS;
  if (t >= INK2_D_REL) return;
  float v = r_in[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] *
            r_scale[h * INK2_D_REL + t];
  float sq = v * v;
  for (uint off = INK2_D_REL / 2u; off > 0u; off >>= 1u) sq += simd_shuffle_xor(sq, off);
  r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] =
      bf(v * min(INK2_REL_CLIP / (sqrt(sq) + INK2_CLIP_EPS), 1.0f));
}

// Fused batched static K/V short convolution + Q/K/V/R head prep + FP8 KV
// cache store for multi-request sliding visits (batched == 1).
// Grid: x = 64 heads, y = rows. Threadgroup: 128 threads.
kernel void ink2_sconv_qkvr_prep_fp8_batched(device const float *q_in [[buffer(0)]],
                                             device const float *k_raw [[buffer(1)]],
                                             device const float *v_raw [[buffer(2)]],
                                             device const float *r_in [[buffer(3)]],
                                             device const Ink2SconvTarget *k_tgt [[buffer(4)]],
                                             device const float *k_sconv_w [[buffer(5)]],
                                             device const Ink2SconvTarget *v_tgt [[buffer(6)]],
                                             device const float *v_sconv_w [[buffer(7)]],
                                             device const float *q_scale [[buffer(8)]],
                                             device const float *r_scale [[buffer(9)]],
                                             device bfloat *q_out [[buffer(10)]],
                                             device const Ink2KvTarget *kv_tgt [[buffer(11)]],
                                             device float *r_out [[buffer(12)]],
                                             constant Ink2QkvrParam &p [[buffer(13)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  uint head = tg.x, row = tg.y;
  if (row >= p.rows) return;
  uint pos = kv_tgt[row].pos;
  uint ring_rows = kv_tgt[row].ring_rows;
  uint slot = ring_rows ? (pos % ring_rows) : pos;

  if (head < INK2_HEADS) {
    uint h = head;
    float v = q_in[(ulong)row * INK2_Q_DIM + h * INK2_HEAD_DIM + t] *
              q_scale[h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = bf(v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f));
    q_out[((ulong)h * p.q_stride + row) * INK2_HEAD_DIM + t] = bfloat(clipped);
    return;
  }

  if (head < INK2_HEADS + INK2_KV_HEADS) {
    uint h = head - INK2_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    device float *k_ring = k_tgt[row].ring;
    device const float *wc = k_sconv_w + (ulong)c * INK2_SCONV_K;
    float xt = k_raw[(ulong)row * INK2_KV_DIM + c];
    float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
    for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
      if (pos >= lag)
        csum += wc[INK2_SCONV_K - 1u - lag] *
                k_ring[(ulong)((pos - lag) % INK2_SCONV_RING) * INK2_KV_DIM + c];
    }
    k_ring[(ulong)(pos % INK2_SCONV_RING) * INK2_KV_DIM + c] = xt;
    float v = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f);
    float amax = tg_max(fabs(clipped), tmp, t, INK2_HEAD_DIM);
    half h_s256 = ink2_fp8_head_scale256(amax);
    uchar code = amax > 0.0f ? ink2_fp8_encode(clipped * (INK2_FP8_SCALE / float(h_s256))) : 0u;
    device uchar *dst = (device uchar *)kv_tgt[row].k + (ulong)slot * INK2_FP8_KV_ROW_BYTES;
    dst[c] = code;
    if (t == 0u) ((device half *)(dst + INK2_FP8_KV_SCALES_OFF))[h] = h_s256;
    return;
  }

  if (head < INK2_HEADS + 2u * INK2_KV_HEADS) {
    uint h = head - INK2_HEADS - INK2_KV_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    device float *v_ring = v_tgt[row].ring;
    device const float *wc = v_sconv_w + (ulong)c * INK2_SCONV_K;
    float xt = v_raw[(ulong)row * INK2_KV_DIM + c];
    float csum = wc[INK2_SCONV_K - 1u] * xt;
#pragma unroll
    for (uint lag = 1u; lag < INK2_SCONV_K; lag++) {
      if (pos >= lag)
        csum += wc[INK2_SCONV_K - 1u - lag] *
                v_ring[(ulong)((pos - lag) % INK2_SCONV_RING) * INK2_KV_DIM + c];
    }
    v_ring[(ulong)(pos % INK2_SCONV_RING) * INK2_KV_DIM + c] = xt;
    float v = bf((csum + xt) * INK2_SCONV_STATIC_SCALE);
    float inv = rsqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM) / float(INK2_HEAD_DIM) + INK2_RMS_EPS);
    float normed = v * inv;
    float amax = tg_max(fabs(normed), tmp, t, INK2_HEAD_DIM);
    half h_s256 = ink2_fp8_head_scale256(amax);
    uchar code = amax > 0.0f ? ink2_fp8_encode(normed * (INK2_FP8_SCALE / float(h_s256))) : 0u;
    device uchar *dst = (device uchar *)kv_tgt[row].v + (ulong)slot * INK2_FP8_KV_ROW_BYTES;
    dst[c] = code;
    if (t == 0u) ((device half *)(dst + INK2_FP8_KV_SCALES_OFF))[h] = h_s256;
    return;
  }

  uint h = head - INK2_HEADS - 2u * INK2_KV_HEADS;
  if (t >= INK2_D_REL) return;
  float v = r_in[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] *
            r_scale[h * INK2_D_REL + t];
  float sq = v * v;
  for (uint off = INK2_D_REL / 2u; off > 0u; off >>= 1u) sq += simd_shuffle_xor(sq, off);
  r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] =
      bf(v * min(INK2_REL_CLIP / (sqrt(sq) + INK2_CLIP_EPS), 1.0f));
}

// Fuses the 3 state copies at core loop pass boundaries:
// prev_blk = blk_src, prev_cur = cur, cur = pre_loop_cur.
// Grid: ceil(count / 256), TG: 256.
kernel void ink2_loop_reset_copy(device const float *blk_src [[buffer(0)]],
                                 device float *prev_blk [[buffer(1)]],
                                 device float *cur [[buffer(2)]],
                                 device float *prev_cur [[buffer(3)]],
                                 device const float *pre_loop_cur [[buffer(4)]],
                                 constant uint &count [[buffer(5)]],
                                 uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  prev_blk[i] = blk_src[i];
  prev_cur[i] = cur[i];
  cur[i] = pre_loop_cur[i];
}

// ---- optimized prefill kernels ----

// Parameters for staging past sliding-window KV rows into a contiguous BF16 slab.
struct Ink2SlideStageParam {
  // First historical token position, number of history rows, ring capacity.
  uint hist_lo, hist_n, ring_rows;
};

// Copies past BF16 sliding-window K and V rows [hist_lo .. hist_lo + hist_n - 1]
// from the rolling ring into contiguous BF16 slabs before chunked prefill writes
// new rows into the ring. Grid: hist_n, TG: 256 threads (4 bfloat values/thread).
kernel void ink2_slide_kv_stage(device const bfloat *k_ring [[buffer(0)]],
                                device const bfloat *v_ring [[buffer(1)]],
                                device bfloat *k_slab [[buffer(2)]],
                                device bfloat *v_slab [[buffer(3)]],
                                constant Ink2SlideStageParam &p [[buffer(4)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  if (row >= p.hist_n) return;
  uint slot = (p.hist_lo + row) % p.ring_rows;
  uint kv_dim4 = INK2_KV_DIM / 4u;
  ((device bfloat4 *)(k_slab + (ulong)row * INK2_KV_DIM))[t] =
      ((device const bfloat4 *)(k_ring + (ulong)slot * INK2_KV_DIM))[t];
  ((device bfloat4 *)(v_slab + (ulong)row * INK2_KV_DIM))[t] =
      ((device const bfloat4 *)(v_ring + (ulong)slot * INK2_KV_DIM))[t];
  (void)kv_dim4;
}

// Dequantizes past packed-FP8 sliding-window K and V rows into contiguous BF16
// slabs before chunked prefill writes new rows into the ring. Grid: hist_n, TG: 256.
kernel void ink2_slide_kv_stage_fp8(device const uchar *k_ring [[buffer(0)]],
                                    device const uchar *v_ring [[buffer(1)]],
                                    device bfloat *k_slab [[buffer(2)]],
                                    device bfloat *v_slab [[buffer(3)]],
                                    constant Ink2SlideStageParam &p [[buffer(4)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]]) {
  if (row >= p.hist_n) return;
  uint slot = (p.hist_lo + row) % p.ring_rows;
  uint kv_h = t >> 5u;
  device const uchar *ksrc = k_ring + (ulong)slot * INK2_FP8_KV_ROW_BYTES;
  device const uchar *vsrc = v_ring + (ulong)slot * INK2_FP8_KV_ROW_BYTES;
  float ksc = float(((device const half *)(ksrc + INK2_FP8_KV_SCALES_OFF))[kv_h]);
  float vsc = float(((device const half *)(vsrc + INK2_FP8_KV_SCALES_OFF))[kv_h]);
  uint kq = ((device const uint *)ksrc)[t];
  uint vq = ((device const uint *)vsrc)[t];
  ((device bfloat4 *)(k_slab + (ulong)row * INK2_KV_DIM))[t] = bfloat4(fp8x4(kq) * ksc);
  ((device bfloat4 *)(v_slab + (ulong)row * INK2_KV_DIM))[t] = bfloat4(fp8x4(vq) * vsc);
}

// Parameters for sliding-window prefill Q/K/V/R head prep writing both the
// rolling state ring and contiguous BF16 prefill slabs plus head-major BF16 R.
struct Ink2SlidePrepParam {
  // Active rows, Q/R head-major stride, chunk pos0, history rows in slab, ring rows.
  uint rows, q_stride, pos0, hist_n, ring_rows;
};

// Sliding-window prefill head prep (BF16 KV): writes BF16 Q (head-major), BF16
// K/V to both the rolling ring and contiguous slab[hist_n + row], and FP32 R.
// Grid: (64, rows, 1), TG: 128.
kernel void ink2_qkvr_prep_slide_prefill(device const float *q_in [[buffer(0)]],
                                         device const float *k_in [[buffer(1)]],
                                         device const float *v_in [[buffer(2)]],
                                         device const float *r_in [[buffer(3)]],
                                         device const float *q_scale [[buffer(4)]],
                                         device const float *r_scale [[buffer(5)]],
                                         device bfloat *q_out [[buffer(6)]],
                                         device bfloat *k_ring [[buffer(7)]],
                                         device bfloat *v_ring [[buffer(8)]],
                                         device bfloat *k_slab [[buffer(9)]],
                                         device bfloat *v_slab [[buffer(10)]],
                                         device float *r_out [[buffer(11)]],
                                         constant Ink2SlidePrepParam &p [[buffer(12)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  uint head = tg.x, row = tg.y;
  if (row >= p.rows) return;
  uint pos = p.pos0 + row;
  uint slot = pos % p.ring_rows;
  uint slab_row = p.hist_n + row;

  if (head < INK2_HEADS) {
    uint h = head;
    float v = q_in[(ulong)row * INK2_Q_DIM + h * INK2_HEAD_DIM + t] *
              q_scale[h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = bf(v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f));
    q_out[((ulong)h * p.q_stride + row) * INK2_HEAD_DIM + t] = bfloat(clipped);
    return;
  }
  if (head < INK2_HEADS + INK2_KV_HEADS) {
    uint h = head - INK2_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    float v = k_in[(ulong)row * INK2_KV_DIM + c];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    bfloat out_v = bfloat(bf(v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f)));
    k_ring[(ulong)slot * INK2_KV_DIM + c] = out_v;
    k_slab[(ulong)slab_row * INK2_KV_DIM + c] = out_v;
    return;
  }
  if (head < INK2_HEADS + 2u * INK2_KV_HEADS) {
    uint h = head - INK2_HEADS - INK2_KV_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    float v = v_in[(ulong)row * INK2_KV_DIM + c];
    float inv = rsqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM) / float(INK2_HEAD_DIM) + INK2_RMS_EPS);
    bfloat out_v = bfloat(bf(v * inv));
    v_ring[(ulong)slot * INK2_KV_DIM + c] = out_v;
    v_slab[(ulong)slab_row * INK2_KV_DIM + c] = out_v;
    return;
  }
  uint h = head - INK2_HEADS - 2u * INK2_KV_HEADS;
  if (t >= INK2_D_REL) return;
  float v = r_in[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] *
            r_scale[h * INK2_D_REL + t];
  float sq = v * v;
  for (uint off = INK2_D_REL / 2u; off > 0u; off >>= 1u) sq += simd_shuffle_xor(sq, off);
  r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] =
      bf(v * min(INK2_REL_CLIP / (sqrt(sq) + INK2_CLIP_EPS), 1.0f));
}

// Sliding-window prefill head prep (FP8 KV): encodes K/V to packed FP8 in the
// rolling ring and writes the FP8-dequantized BF16 directly into slab[hist_n + row].
// Grid: (64, rows, 1), TG: 128.
kernel void ink2_qkvr_prep_fp8_slide_prefill(device const float *q_in [[buffer(0)]],
                                             device const float *k_in [[buffer(1)]],
                                             device const float *v_in [[buffer(2)]],
                                             device const float *r_in [[buffer(3)]],
                                             device const float *q_scale [[buffer(4)]],
                                             device const float *r_scale [[buffer(5)]],
                                             device bfloat *q_out [[buffer(6)]],
                                             device uchar *k_ring [[buffer(7)]],
                                             device uchar *v_ring [[buffer(8)]],
                                             device bfloat *k_slab [[buffer(9)]],
                                             device bfloat *v_slab [[buffer(10)]],
                                             device float *r_out [[buffer(11)]],
                                             constant Ink2SlidePrepParam &p [[buffer(12)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[INK2_SIMD];
  uint head = tg.x, row = tg.y;
  if (row >= p.rows) return;
  uint pos = p.pos0 + row;
  uint slot = pos % p.ring_rows;
  uint slab_row = p.hist_n + row;

  if (head < INK2_HEADS) {
    uint h = head;
    float v = q_in[(ulong)row * INK2_Q_DIM + h * INK2_HEAD_DIM + t] *
              q_scale[h * INK2_HEAD_DIM + t];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = bf(v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f));
    q_out[((ulong)h * p.q_stride + row) * INK2_HEAD_DIM + t] = bfloat(clipped);
    return;
  }
  if (head < INK2_HEADS + INK2_KV_HEADS) {
    uint h = head - INK2_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    float v = k_in[(ulong)row * INK2_KV_DIM + c];
    float norm = sqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM));
    float clipped = v * min(INK2_QK_CLIP / (norm + INK2_CLIP_EPS), 1.0f);
    float amax = tg_max(fabs(clipped), tmp, t, INK2_HEAD_DIM);
    half h_s256 = ink2_fp8_head_scale256(amax);
    uchar code = amax > 0.0f ? ink2_fp8_encode(clipped * (INK2_FP8_SCALE / float(h_s256))) : 0u;
    device uchar *dst = k_ring + (ulong)slot * INK2_FP8_KV_ROW_BYTES;
    dst[c] = code;
    if (t == 0u) ((device half *)(dst + INK2_FP8_KV_SCALES_OFF))[h] = h_s256;
    k_slab[(ulong)slab_row * INK2_KV_DIM + c] = bfloat(ink2_fp8_raw(code) * float(h_s256));
    return;
  }
  if (head < INK2_HEADS + 2u * INK2_KV_HEADS) {
    uint h = head - INK2_HEADS - INK2_KV_HEADS;
    uint c = h * INK2_HEAD_DIM + t;
    float v = v_in[(ulong)row * INK2_KV_DIM + c];
    float inv = rsqrt(tg_sum(v * v, tmp, t, INK2_HEAD_DIM) / float(INK2_HEAD_DIM) + INK2_RMS_EPS);
    float normed = v * inv;
    float amax = tg_max(fabs(normed), tmp, t, INK2_HEAD_DIM);
    half h_s256 = ink2_fp8_head_scale256(amax);
    uchar code = amax > 0.0f ? ink2_fp8_encode(normed * (INK2_FP8_SCALE / float(h_s256))) : 0u;
    device uchar *dst = v_ring + (ulong)slot * INK2_FP8_KV_ROW_BYTES;
    dst[c] = code;
    if (t == 0u) ((device half *)(dst + INK2_FP8_KV_SCALES_OFF))[h] = h_s256;
    v_slab[(ulong)slab_row * INK2_KV_DIM + c] = bfloat(ink2_fp8_raw(code) * float(h_s256));
    return;
  }
  uint h = head - INK2_HEADS - 2u * INK2_KV_HEADS;
  if (t >= INK2_D_REL) return;
  float v = r_in[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] *
            r_scale[h * INK2_D_REL + t];
  float sq = v * v;
  for (uint off = INK2_D_REL / 2u; off > 0u; off >>= 1u) sq += simd_shuffle_xor(sq, off);
  r_out[((ulong)row * INK2_HEADS + h) * INK2_D_REL + t] =
      bf(v * min(INK2_REL_CLIP / (sqrt(sq) + INK2_CLIP_EPS), 1.0f));
}

// Maximum pairs packed into one prefill MoE matrix tile.
constant constexpr uint INK2_MM_GROUP_MAX = 64u;
// Exact power-of-2 unscale for half2 NVFP4 staging: e2m1x2 (2^-14) * fp8_x128 (2^7) = 2^-7.
constant constexpr float INK2_NVFP4_F16_UNSCALE = 128.0f;

// Gathers FP32 hidden rows indexed by `ptok[pair]` into FP16 rows for fast
// half-precision NVFP4 and native hardware MXFP8 prefill MoE GEMMs.
kernel void ink2_moe_gather_f16(device const float4 *x [[buffer(0)]],
                                device const int *ptok [[buffer(1)]],
                                device half4 *x_f16 [[buffer(2)]],
                                constant uint &dim4 [[buffer(3)]],
                                uint2 i [[thread_position_in_grid]]) {
  if (i.x >= dim4) return;
  x_f16[(ulong)i.y * dim4 + i.x] = half4(x[(ulong)ptok[i.y] * dim4 + i.x]);
}

// Decodes one FP8 E4M3 scale byte as true_scale * 2^7 in exact FP16 (covers all
// normals and subnormals up to 448 * 128 = 57344 <= 65504 without overflow).
inline half ink2_fp8_scale_x128(uchar b) {
  return as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))) * half(32768.0h);
}

// Decodes 8 NVFP4 nibbles times FP16 scale*2^7 into exact FP16 (true * 2^-7).
inline void ink2_fp4x8_f16(uint u, half sc, thread half4 &a, thread half4 &b) {
  half2 h0 = e2m1x2((u & 0xFu) | ((u & 0xF0u) << 12)) * sc;
  half2 h1 = e2m1x2(((u >> 8) & 0xFu) | ((u & 0xF000u) << 4)) * sc;
  half2 h2 = e2m1x2(((u >> 16) & 0xFu) | ((u >> 4) & 0xF0000u)) * sc;
  half2 h3 = e2m1x2(((u >> 24) & 0xFu) | ((u >> 12) & 0xF0000u)) * sc;
  a = half4(h0, h1);
  b = half4(h2, h3);
}

// Decodes one preloaded NVFP4 half-tile into threadgroup FP16 memory using pure
// half2 ALU (100% bit-exact for all E2M1 x FP8 E4M3 pairs; epilogue applies 2^7).
inline void ink2_store_nvfp4_f16(Ink2Nvfp4RawHalf h, threadgroup half *ws, uint t) {
  uint r_local = t >> 1u, half_k = t & 1u;
  threadgroup half4 *dst =
      (threadgroup half4 *)(ws + r_local * INK2_MM_TILE + half_k * INK2_STAGE_HALF_K);
  if (h.valid) {
    half sc0 = ink2_fp8_scale_x128(h.s0);
    half sc1 = ink2_fp8_scale_x128(h.s1);
    half4 a, b, c, d;
    ink2_fp4x8_f16(h.q.x, sc0, a, b);
    dst[0] = a;
    dst[1] = b;
    ink2_fp4x8_f16(h.q.y, sc0, c, d);
    dst[2] = c;
    dst[3] = d;
    ink2_fp4x8_f16(h.q.z, sc1, a, b);
    dst[4] = a;
    dst[5] = b;
    ink2_fp4x8_f16(h.q.w, sc1, c, d);
    dst[6] = c;
    dst[7] = d;
  } else {
    for (uint i = 0u; i < INK2_STAGE_VEC4S; i++) dst[i] = half4(0.0h);
  }
}

// Shared threadgroup buffer aliased between 64x64 FP16 weight staging (8 KiB)
// and 64x64 FP32 SwiGLU output staging (16 KiB).
union Ink2MoeUpF16Smem {
  half ws[INK2_MM_TILE * INK2_MM_TILE];
  float out_tile[INK2_MM_TILE * INK2_MM_TILE];
};

// Adaptive 32/64/128-row FP16-activation NVFP4 w13 + softcapped SwiGLU kernel.
// Shares each dequantized 64x64 weight tile across 2x64 rows when count > 64,
// and halves matrix work with a 32x64 tile when count <= 32.
// Grid: x = n / 64, y = ntiles. TG: 128 threads.
kernel void ink2_moe_nvfp4_up_mm_f16(device const Ink2ExpertRef *experts [[buffer(0)]],
                                     device const float *factor13 [[buffer(1)]],
                                     device const half *x_f16 [[buffer(2)]],
                                     device const Ink2MoeTile *tiles [[buffer(3)]],
                                     device half *h_out [[buffer(4)]],
                                     constant Ink2MoeParam &p [[buffer(5)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint t [[thread_index_in_threadgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count <= INK2_MV_MAX_M) return;

  threadgroup Ink2MoeUpF16Smem smem;
  uint n0 = tg.x * INK2_MM_TILE;
  Ink2ExpertRef er = experts[tl.expert];
  device const uchar *we = er.w13;
  device const uchar *se = er.s13;
  float ef = factor13[tl.expert] * INK2_NVFP4_F16_UNSCALE;
  uint inter = p.n / 2u, pair_col0 = n0 / 2u;
  constexpr uint HALF_TILE = INK2_MM_TILE / 2u;

  tensor<device half, dextents<int32_t, 2>, tensor_inline> tx(
      (device half *)x_f16, dextents<int32_t, 2>(p.k, p.npairs + INK2_MM_GROUP_MAX));
  tensor<threadgroup half, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> tw(
      smem.ws, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());

  if (tl.count <= 32u) {
    constexpr auto desc32 = matmul2d_descriptor(
        32, INK2_MM_TILE, INK2_MM_TILE, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc32, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) c[i] = 0.0f;
    Ink2Nvfp4RawHalf cur = ink2_load_nvfp4_raw(we, se, n0, 0u, p.n, p.k, t);
    for (uint k0 = 0u; k0 < p.k; k0 += INK2_MM_TILE) {
      ink2_store_nvfp4_f16(cur, smem.ws, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k0 + INK2_MM_TILE < p.k)
        cur = ink2_load_nvfp4_raw(we, se, n0, k0 + INK2_MM_TILE, p.n, p.k, t);
      auto a = tx.slice(k0, tl.start);
      op.run(a, tw, c);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<threadgroup float, extents<int32_t, INK2_MM_TILE, 32>, tensor_inline> to(
        smem.out_tile, extents<int32_t, INK2_MM_TILE, 32>());
    c.store(to);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = t; idx < tl.count * HALF_TILE; idx += INK2_MM_SIMDGROUPS * INK2_SIMD) {
      uint r = idx / HALF_TILE, j = idx % HALF_TILE;
      float g = bf(smem.out_tile[r * INK2_MM_TILE + 2u * j] * ef);
      float u = bf(smem.out_tile[r * INK2_MM_TILE + 2u * j + 1u] * ef);
      h_out[(ulong)(tl.start + r) * inter + pair_col0 + j] =
          half(ink2_softcapped_swiglu(g, u, p.gate_cap, p.up_cap));
    }
    return;
  }

  constexpr auto desc64 = matmul2d_descriptor(
      INK2_MM_TILE, INK2_MM_TILE, INK2_MM_TILE, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc64, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  Ink2Nvfp4RawHalf cur = ink2_load_nvfp4_raw(we, se, n0, 0u, p.n, p.k, t);
  for (uint k0 = 0u; k0 < p.k; k0 += INK2_MM_TILE) {
    ink2_store_nvfp4_f16(cur, smem.ws, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + INK2_MM_TILE < p.k)
      cur = ink2_load_nvfp4_raw(we, se, n0, k0 + INK2_MM_TILE, p.n, p.k, t);
    auto a = tx.slice(k0, tl.start);
    op.run(a, tw, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tensor<threadgroup float, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> to(
      smem.out_tile, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());
  c.store(to);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = t; idx < tl.count * HALF_TILE; idx += INK2_MM_SIMDGROUPS * INK2_SIMD) {
    uint r = idx / HALF_TILE, j = idx % HALF_TILE;
    float g = bf(smem.out_tile[r * INK2_MM_TILE + 2u * j] * ef);
    float u = bf(smem.out_tile[r * INK2_MM_TILE + 2u * j + 1u] * ef);
    h_out[(ulong)(tl.start + r) * inter + pair_col0 + j] =
        half(ink2_softcapped_swiglu(g, u, p.gate_cap, p.up_cap));
  }
}

// Adaptive 32/64-row FP16-activation NVFP4 w2 kernel.
// Grid: x = n / 64, y = ntiles. TG: 128 threads.
kernel void ink2_moe_nvfp4_down_mm_f16(device const Ink2ExpertRef *experts [[buffer(0)]],
                                       device const float *factor2 [[buffer(1)]],
                                       device const half *h_f16 [[buffer(2)]],
                                       device const float *pw [[buffer(3)]],
                                       device const Ink2MoeTile *tiles [[buffer(4)]],
                                       device float *y_out [[buffer(5)]],
                                       constant Ink2MoeParam &p [[buffer(6)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint t [[thread_index_in_threadgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count <= INK2_MV_MAX_M) return;

  threadgroup half ws[INK2_MM_TILE * INK2_MM_TILE];
  uint n0 = tg.x * INK2_MM_TILE;
  Ink2ExpertRef er = experts[tl.expert];
  device const uchar *we = er.w2;
  device const uchar *se = er.s2;
  float ef = factor2[tl.expert] * INK2_NVFP4_F16_UNSCALE;

  tensor<device half, dextents<int32_t, 2>, tensor_inline> tx(
      (device half *)h_f16, dextents<int32_t, 2>(p.k, p.npairs + INK2_MM_GROUP_MAX));
  tensor<threadgroup half, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> tw(
      ws, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());

  if (tl.count <= 32u) {
    constexpr auto desc32 = matmul2d_descriptor(
        32, INK2_MM_TILE, INK2_MM_TILE, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc32, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) c[i] = 0.0f;
    Ink2Nvfp4RawHalf cur = ink2_load_nvfp4_raw(we, se, n0, 0u, p.n, p.k, t);
    for (uint k0 = 0u; k0 < p.k; k0 += INK2_MM_TILE) {
      ink2_store_nvfp4_f16(cur, ws, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k0 + INK2_MM_TILE < p.k)
        cur = ink2_load_nvfp4_raw(we, se, n0, k0 + INK2_MM_TILE, p.n, p.k, t);
      auto a = tx.slice(k0, tl.start);
      op.run(a, tw, c);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) {
        auto at = c.get_multidimensional_index(i);
        uint col = n0 + at[0], r = at[1];
        if (r < tl.count && col < p.n) {
          uint pair = tl.start + r;
          y_out[(ulong)pair * p.n + col] = bf(c[i] * ef) * pw[pair];
        }
      }
    return;
  }

  constexpr auto desc64 = matmul2d_descriptor(
      INK2_MM_TILE, INK2_MM_TILE, INK2_MM_TILE, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc64, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  Ink2Nvfp4RawHalf cur = ink2_load_nvfp4_raw(we, se, n0, 0u, p.n, p.k, t);
  for (uint k0 = 0u; k0 < p.k; k0 += INK2_MM_TILE) {
    ink2_store_nvfp4_f16(cur, ws, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + INK2_MM_TILE < p.k)
      cur = ink2_load_nvfp4_raw(we, se, n0, k0 + INK2_MM_TILE, p.n, p.k, t);
    auto a = tx.slice(k0, tl.start);
    op.run(a, tw, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = n0 + at[0], r = at[1];
      if (r < tl.count && col < p.n) {
        uint pair = tl.start + r;
        y_out[(ulong)pair * p.n + col] = bf(c[i] * ef) * pw[pair];
      }
    }
}

// Native hardware blockwise MXFP8 weight tensor (E4M3 codes + UE8M0 32x1 scales).
using Ink2Mxfp8 = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline,
                         tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;
inline Ink2Mxfp8 ink2_mxfp8_tensor(device const uchar *w, device const uchar *s, int k, int n) {
  return Ink2Mxfp8((device uchar *)w, dextents<int32_t, 2>(k, n),
                   tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
                       (device uchar *)s));
}

// Native hardware half x MXFP8 w13 + softcapped SwiGLU kernel (zero software
// weight dequant, zero K-loop barriers, adaptive 32/64-row tiling).
// Grid: x = n / 64, y = ntiles. TG: 128 threads.
kernel void ink2_moe_mxfp8_up_mm_f16(device const Ink2ExpertRef *experts [[buffer(0)]],
                                     device const half *x_f16 [[buffer(1)]],
                                     device const Ink2MoeTile *tiles [[buffer(2)]],
                                     device half *h_out [[buffer(3)]],
                                     constant Ink2MoeParam &p [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint t [[thread_index_in_threadgroup]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count <= INK2_MV_MAX_M) return;

  constexpr uint MK = 128u;
  threadgroup float out_tile[INK2_MM_TILE * INK2_MM_TILE];
  uint n0 = tg.x * INK2_MM_TILE;
  Ink2ExpertRef er = experts[tl.expert];
  Ink2Mxfp8 tw = ink2_mxfp8_tensor(er.w13, er.s13, int(p.k), int(p.n));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tx(
      (device half *)x_f16, dextents<int32_t, 2>(p.k, p.npairs + INK2_MM_GROUP_MAX));
  uint inter = p.n / 2u, pair_col0 = n0 / 2u;
  constexpr uint HALF_TILE = INK2_MM_TILE / 2u;

  if (tl.count <= 32u) {
    constexpr auto desc32 = matmul2d_descriptor(
        32, INK2_MM_TILE, MK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc32, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)),
                                                   decltype(tw.slice(0, 0)), float>();
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) c[i] = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += MK) {
      auto a = tx.slice(k0, tl.start);
      auto b = tw.slice(k0, n0);
      op.run(a, b, c);
    }
    tensor<threadgroup float, extents<int32_t, INK2_MM_TILE, 32>, tensor_inline> to(
        out_tile, extents<int32_t, INK2_MM_TILE, 32>());
    c.store(to);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = t; idx < tl.count * HALF_TILE; idx += INK2_MM_SIMDGROUPS * INK2_SIMD) {
      uint r = idx / HALF_TILE, j = idx % HALF_TILE;
      float g = bf(out_tile[r * INK2_MM_TILE + 2u * j]);
      float u = bf(out_tile[r * INK2_MM_TILE + 2u * j + 1u]);
      h_out[(ulong)(tl.start + r) * inter + pair_col0 + j] =
          half(ink2_softcapped_swiglu(g, u, p.gate_cap, p.up_cap));
    }
    return;
  }

  constexpr auto desc64 = matmul2d_descriptor(
      INK2_MM_TILE, INK2_MM_TILE, MK, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc64, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)),
                                                 decltype(tw.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;
  for (uint k0 = 0u; k0 < p.k; k0 += MK) {
    auto b = tw.slice(k0, n0);
    auto a = tx.slice(k0, tl.start);
    op.run(a, b, c);
  }
  tensor<threadgroup float, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>, tensor_inline> to(
      out_tile, extents<int32_t, INK2_MM_TILE, INK2_MM_TILE>());
  c.store(to);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = t; idx < tl.count * HALF_TILE; idx += INK2_MM_SIMDGROUPS * INK2_SIMD) {
    uint r = idx / HALF_TILE, j = idx % HALF_TILE;
    float g = bf(out_tile[r * INK2_MM_TILE + 2u * j]);
    float u = bf(out_tile[r * INK2_MM_TILE + 2u * j + 1u]);
    h_out[(ulong)(tl.start + r) * inter + pair_col0 + j] =
        half(ink2_softcapped_swiglu(g, u, p.gate_cap, p.up_cap));
  }
}

// Native hardware half x MXFP8 w2 kernel (zero threadgroup memory, zero K-loop
// barriers, adaptive 32/64-row tiling). Grid: x = n / 64, y = ntiles. TG: 128.
kernel void ink2_moe_mxfp8_down_mm_f16(device const Ink2ExpertRef *experts [[buffer(0)]],
                                       device const half *h_f16 [[buffer(1)]],
                                       device const float *pw [[buffer(2)]],
                                       device const Ink2MoeTile *tiles [[buffer(3)]],
                                       device float *y_out [[buffer(4)]],
                                       constant Ink2MoeParam &p [[buffer(5)]],
                                       uint2 tg [[threadgroup_position_in_grid]]) {
  Ink2MoeTile tl = tiles[tg.y];
  if (tl.count <= INK2_MV_MAX_M) return;

  constexpr uint MK = 128u;
  uint n0 = tg.x * INK2_MM_TILE;
  Ink2ExpertRef er = experts[tl.expert];
  Ink2Mxfp8 tw = ink2_mxfp8_tensor(er.w2, er.s2, int(p.k), int(p.n));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tx(
      (device half *)h_f16, dextents<int32_t, 2>(p.k, p.npairs + INK2_MM_GROUP_MAX));

  if (tl.count <= 32u) {
    constexpr auto desc32 = matmul2d_descriptor(
        32, INK2_MM_TILE, MK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc32, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)),
                                                   decltype(tw.slice(0, 0)), float>();
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) c[i] = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += MK) {
      auto a = tx.slice(k0, tl.start);
      auto b = tw.slice(k0, n0);
      op.run(a, b, c);
    }
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) {
        auto at = c.get_multidimensional_index(i);
        uint col = n0 + at[0], r = at[1];
        if (r < tl.count && col < p.n) {
          uint pair = tl.start + r;
          y_out[(ulong)pair * p.n + col] = bf(c[i]) * pw[pair];
        }
      }
    return;
  }

  constexpr auto desc64 = matmul2d_descriptor(
      INK2_MM_TILE, INK2_MM_TILE, MK, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc64, execution_simdgroups<INK2_MM_SIMDGROUPS>> op;
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)),
                                                 decltype(tw.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;
  for (uint k0 = 0u; k0 < p.k; k0 += MK) {
    auto b = tw.slice(k0, n0);
    auto a = tx.slice(k0, tl.start);
    op.run(a, b, c);
  }
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = n0 + at[0], r = at[1];
      if (r < tl.count && col < p.n) {
        uint pair = tl.start + r;
        y_out[(ulong)pair * p.n + col] = bf(c[i]) * pw[pair];
      }
    }
}

// Groups arbitrary-size prefill routed (token, expert) pairs deterministically
// on GPU in exact token order into compacted mv_tiles (1..8 pairs) and 64-pair
// mm_tiles (9..64 pairs), emitting indirect dispatch arguments in indirect[0..14].
// Grid: 1 threadgroup of 128 threads (one thread per expert 0..127).
kernel void ink2_moe_group_prefill(device const uint *route_ids [[buffer(0)]],
                                   device const float *route_w [[buffer(1)]],
                                   device int *ptok [[buffer(2)]],
                                   device float *pw [[buffer(3)]],
                                   device int *tp [[buffer(4)]],
                                   device Ink2MoeTile *mv_tiles [[buffer(5)]],
                                   device Ink2MoeTile *mm_tiles [[buffer(6)]],
                                   device uint *indirect [[buffer(7)]],
                                   constant Ink2MoeGroupIndParam &p [[buffer(8)]],
                                   uint t [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_pairs[INK2_ROUTE_SGS];
  threadgroup uint sg_mv[INK2_ROUTE_SGS];
  threadgroup uint sg_mm[INK2_ROUTE_SGS];

  uint npairs = p.rows * p.topk;
  uint npairs4 = npairs >> 2u;
  device const uint4 *rids4 = (device const uint4 *)route_ids;
  uint cnt = 0u;
  for (uint i = 0u; i < npairs4; i++) {
    uint4 v = rids4[i];
    cnt += uint(v.x == t) + uint(v.y == t) + uint(v.z == t) + uint(v.w == t);
  }
  for (uint i = npairs4 << 2u; i < npairs; i++)
    if (route_ids[i] == t) cnt++;

  uint full_mm = cnt / INK2_MM_GROUP_MAX;
  uint rem = cnt - full_mm * INK2_MM_GROUP_MAX;
  uint mv_n = (rem > 0u && rem <= INK2_MV_MAX_M) ? 1u : 0u;
  uint mm_n = full_mm + (rem > INK2_MV_MAX_M ? 1u : 0u);

  uint p_in_sg = simd_prefix_exclusive_sum(cnt);
  uint p_sg_tot = simd_sum(cnt);
  uint mv_in_sg = simd_prefix_exclusive_sum(mv_n);
  uint mv_sg_tot = simd_sum(mv_n);
  uint mm_in_sg = simd_prefix_exclusive_sum(mm_n);
  uint mm_sg_tot = simd_sum(mm_n);
  if (lane == 0u) {
    sg_pairs[sg] = p_sg_tot;
    sg_mv[sg] = mv_sg_tot;
    sg_mm[sg] = mm_sg_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint p_base = 0u, mv_base = 0u, mm_base = 0u, tot_mv = 0u, tot_mm = 0u;
  for (uint g = 0u; g < INK2_ROUTE_SGS; g++) {
    if (g < sg) {
      p_base += sg_pairs[g];
      mv_base += sg_mv[g];
      mm_base += sg_mm[g];
    }
    tot_mv += sg_mv[g];
    tot_mm += sg_mm[g];
  }

  uint start = p_base + p_in_sg;
  if (mm_n) {
    uint base_tile = mm_base + mm_in_sg;
    for (uint k = 0u; k < mm_n; k++) {
      uint off = k * INK2_MM_GROUP_MAX;
      uint take = min(INK2_MM_GROUP_MAX, cnt - off);
      mm_tiles[base_tile + k] = Ink2MoeTile{t, start + off, take, 0u};
    }
  }
  if (mv_n) {
    uint mv_off = full_mm * INK2_MM_GROUP_MAX;
    mv_tiles[mv_base + mv_in_sg] = Ink2MoeTile{t, start + mv_off, rem, 0u};
  }

  uint pos = start;
  for (uint i = 0u; i < npairs4; i++) {
    uint4 v = rids4[i];
    uint base = i << 2u;
    if (v.x == t) {
      ptok[pos] = int(base / p.topk);
      pw[pos] = route_w[base];
      tp[base] = int(pos++);
    }
    if (v.y == t) {
      uint idx = base + 1u;
      ptok[pos] = int(idx / p.topk);
      pw[pos] = route_w[idx];
      tp[idx] = int(pos++);
    }
    if (v.z == t) {
      uint idx = base + 2u;
      ptok[pos] = int(idx / p.topk);
      pw[pos] = route_w[idx];
      tp[idx] = int(pos++);
    }
    if (v.w == t) {
      uint idx = base + 3u;
      ptok[pos] = int(idx / p.topk);
      pw[pos] = route_w[idx];
      tp[idx] = int(pos++);
    }
  }
  for (uint i = npairs4 << 2u; i < npairs; i++) {
    if (route_ids[i] == t) {
      ptok[pos] = int(i / p.topk);
      pw[pos] = route_w[i];
      tp[i] = int(pos++);
    }
  }

  if (t == 0u) {
    indirect[0] = tot_mv ? p.gx13_mv : 0u;
    indirect[1] = tot_mv;
    indirect[2] = tot_mv ? 1u : 0u;
    indirect[3] = tot_mv ? p.gx2_mv : 0u;
    indirect[4] = tot_mv;
    indirect[5] = tot_mv ? 1u : 0u;
    indirect[6] = tot_mm ? p.gx_gather : 0u;
    indirect[7] = tot_mm ? npairs : 0u;
    indirect[8] = tot_mm ? 1u : 0u;
    indirect[9] = tot_mm ? p.gx13_mm : 0u;
    indirect[10] = tot_mm;
    indirect[11] = tot_mm ? 1u : 0u;
    indirect[12] = tot_mm ? p.gx2_mm : 0u;
    indirect[13] = tot_mm;
    indirect[14] = tot_mm ? 1u : 0u;
  }
}

// Hardware matmul2d message gate apply for prefill (rank == 64):
// out = (1 - tanh(g @ forget_w^T)) * h + tanh(g @ gain_w^T) * m.
// Grid: (ceil(dim / 64), ceil(rows / 64), 1), TG: 128 threads.
kernel void ink2_msg_gate_apply_mm(device const float *h [[buffer(0)]],
                                   device const float *m [[buffer(1)]],
                                   device const float *g [[buffer(2)]],
                                   device const bfloat *forget_w [[buffer(3)]],
                                   device const bfloat *gain_w [[buffer(4)]],
                                   device float *out [[buffer(5)]],
                                   constant Ink2MsgGateParam &p [[buffer(6)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint t [[thread_index_in_threadgroup]]) {
  constexpr uint TM = 64u, TN = 64u, TK = 64u;
  threadgroup bfloat gs[TM * TK];
  uint n0 = tg.x * TN, m0 = tg.y * TM;
  if (n0 >= p.dim || m0 >= p.rows) return;

  // Cooperatively load g[m0..m0+63, 0..63] into BF16 threadgroup memory (1024 float4s / 128 = 8).
  for (uint idx = t; idx < (TM * TK) / 4u; idx += 128u) {
    uint lr = idx >> 4u;
    uint lc4 = idx & 15u;
    uint gr = m0 + lr;
    float4 v = gr < p.rows ? ((device const float4 *)(g + (ulong)gr * TK))[lc4] : float4(0.0f);
    ((threadgroup bfloat4 *)gs)[idx] = bfloat4(v);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc =
      matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, TK, TM>, tensor_inline> txg(
      gs, extents<int32_t, TK, TM>());
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> twf(
      (device bfloat *)forget_w, dextents<int32_t, 2>(TK, p.dim));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> twg(
      (device bfloat *)gain_w, dextents<int32_t, 2>(TK, p.dim));
  auto wf = twf.slice(0, n0);
  auto wg = twg.slice(0, n0);
  auto cf = op.get_destination_cooperative_tensor<decltype(txg), decltype(wf), float>();
  auto cg = op.get_destination_cooperative_tensor<decltype(txg), decltype(wg), float>();
  op.run(txg, wf, cf);
  op.run(txg, wg, cg);

  for (uint16_t i = 0; i < cf.get_capacity(); i++) {
    if (cf.is_valid_element(i)) {
      auto at = cf.get_multidimensional_index(i);
      uint col = n0 + at[0], row = m0 + at[1];
      if (row < p.rows && col < p.dim) {
        ulong off = (ulong)row * p.dim + col;
        out[off] = (1.0f - tanh(cf[i])) * h[off] + tanh(cg[i]) * m[off];
      }
    }
  }
}

// 3-way hardware matmul2d message gate apply for prefill (Q/K/V streams on tg.z).
// Grid: (ceil(dim / 64), ceil(rows / 64), 3), TG: 128 threads.
kernel void ink2_msg_gate_apply_3_mm(device const float *h [[buffer(0)]],
                                     device const float *m [[buffer(1)]],
                                     device const float *g [[buffer(2)]],
                                     device const bfloat *f0 [[buffer(3)]],
                                     device const bfloat *g0 [[buffer(4)]],
                                     device const bfloat *f1 [[buffer(5)]],
                                     device const bfloat *g1 [[buffer(6)]],
                                     device const bfloat *f2 [[buffer(7)]],
                                     device const bfloat *g2 [[buffer(8)]],
                                     device float *out [[buffer(9)]],
                                     constant Ink2Msg3Param &p [[buffer(10)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     uint t [[thread_index_in_threadgroup]]) {
  constexpr uint TM = 64u, TN = 64u, TK = 64u;
  threadgroup bfloat gs[TM * TK];
  uint n0 = tg.x * TN, m0 = tg.y * TM, s = tg.z;
  if (n0 >= p.dim || m0 >= p.rows) return;

  device const float *hs = p.distinct_h ? (h + (ulong)s * p.h_stride_rows * p.dim) : h;
  device const float *ms = m + (ulong)s * p.m_stride_rows * p.dim;
  device const float *g_in = g + (ulong)s * p.rows * TK;
  device const bfloat *fw = s == 0u ? f0 : (s == 1u ? f1 : f2);
  device const bfloat *gw = s == 0u ? g0 : (s == 1u ? g1 : g2);
  device float *os = out + (ulong)s * p.rows * p.dim;

  for (uint idx = t; idx < (TM * TK) / 4u; idx += 128u) {
    uint lr = idx >> 4u;
    uint lc4 = idx & 15u;
    uint gr = m0 + lr;
    float4 v = gr < p.rows ? ((device const float4 *)(g_in + (ulong)gr * TK))[lc4] : float4(0.0f);
    ((threadgroup bfloat4 *)gs)[idx] = bfloat4(v);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc =
      matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, TK, TM>, tensor_inline> txg(
      gs, extents<int32_t, TK, TM>());
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> twf(
      (device bfloat *)fw, dextents<int32_t, 2>(TK, p.dim));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> twg(
      (device bfloat *)gw, dextents<int32_t, 2>(TK, p.dim));
  auto wf = twf.slice(0, n0);
  auto wg = twg.slice(0, n0);
  auto cf = op.get_destination_cooperative_tensor<decltype(txg), decltype(wf), float>();
  auto cg = op.get_destination_cooperative_tensor<decltype(txg), decltype(wg), float>();
  op.run(txg, wf, cf);
  op.run(txg, wg, cg);

  for (uint16_t i = 0; i < cf.get_capacity(); i++) {
    if (cf.is_valid_element(i)) {
      auto at = cf.get_multidimensional_index(i);
      uint col = n0 + at[0], row = m0 + at[1];
      if (row < p.rows && col < p.dim) {
        ulong off = (ulong)row * p.dim + col;
        os[off] = (1.0f - tanh(cf[i])) * hs[off] + tanh(cg[i]) * ms[off];
      }
    }
  }
}

// Helper for 32x64 BF16 activation tile loading (128 threads -> 4 float4s/thread).
struct Ink2X4 {
  float4 v0, v1, v2, v3;
};

inline Ink2X4 ink2_x32_load(device const float *x, uint m0, uint m, uint k, uint k0, uint t) {
  uint lr = t >> 2u;
  uint lc4 = (t & 3u) * 4u;
  uint gr = m0 + lr;
  Ink2X4 r;
  if (gr < m) {
    device const float4 *xp = (device const float4 *)(x + (ulong)gr * k + k0) + lc4;
    r.v0 = xp[0];
    r.v1 = xp[1];
    r.v2 = xp[2];
    r.v3 = xp[3];
  } else {
    r.v0 = r.v1 = r.v2 = r.v3 = float4(0.0f);
  }
  return r;
}

inline void ink2_x32_store(threadgroup bfloat *xs, Ink2X4 r, uint t) {
  uint lr = t >> 2u;
  uint lc4 = (t & 3u) * 4u;
  threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(xs + lr * 64u) + lc4;
  dst[0] = bfloat4(r.v0);
  dst[1] = bfloat4(r.v1);
  dst[2] = bfloat4(r.v2);
  dst[3] = bfloat4(r.v3);
}

// 3-way fused narrow BF16 matmul for loop controller down projections
// (64 x 4608) using 32x64x64 tiles to saturate all GPU cores during prefill.
// Grid: (ceil(m / 32), 3, 1), TG: 128 threads.
kernel void ink2_msg_down_3_mm(device const bfloat *w0 [[buffer(0)]],
                               device const bfloat *w1 [[buffer(1)]],
                               device const bfloat *w2 [[buffer(2)]],
                               device const float *x [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               constant uint2 &mk [[buffer(5)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  constexpr uint TM = 32u, TN = 64u, TK = 64u;
  uint m = mk.x, k = mk.y, s = tg.y;
  uint m0 = tg.x * TM;
  if (m0 >= m) return;
  device const bfloat *w = s == 0u ? w0 : (s == 1u ? w1 : w2);
  device const float *xs_in = x + (ulong)s * m * k;
  device float *ys_out = y + (ulong)s * m * TN;

  threadgroup bfloat xs[TM * TK];
  constexpr auto desc = matmul2d_descriptor(
      TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, TK, TM>, tensor_inline> tx(
      xs, extents<int32_t, TK, TM>());
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      (device bfloat *)w, dextents<int32_t, 2>(k, TN));
  auto c = op.get_destination_cooperative_tensor<decltype(tx), decltype(tw.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  Ink2X4 xc = ink2_x32_load(xs_in, m0, m, k, 0u, t);
  for (uint k0 = 0u; k0 < k; k0 += TK) {
    ink2_x32_store(xs, xc, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + TK < k) xc = ink2_x32_load(xs_in, m0, m, k, k0 + TK, t);
    auto wb = tw.slice(k0, 0);
    op.run(tx, wb, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = at[0], row = m0 + at[1];
      if (row < m && col < TN) ys_out[(ulong)row * TN + col] = bf(c[i]);
    }
}

// Narrow BF16 matmul (n <= 128, e.g. ctrl_mlp.down 64x4608 and router 128x2304)
// using 32x64x64 tiles to double threadgroup parallelism during prefill.
// Grid: (ceil(n / 64) * ceil(m / 32), 1, 1), TG: 128 threads.
kernel void ink2_mm_bf16_narrow(device const bfloat *w [[buffer(0)]],
                                device const float *x [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant MM &p [[buffer(3)]],
                                uint tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  constexpr uint TM = 32u, TN = 64u, TK = 64u;
  uint tiles_n = (p.n + TN - 1u) / TN;
  uint tm = tg / tiles_n, tn = tg - tm * tiles_n;
  uint m0 = tm * TM, n0 = tn * TN;
  if (m0 >= p.m || n0 >= p.n) return;

  threadgroup bfloat xs[TM * TK];
  constexpr auto desc = matmul2d_descriptor(
      TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, TK, TM>, tensor_inline> tx(
      xs, extents<int32_t, TK, TM>());
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      (device bfloat *)w, dextents<int32_t, 2>(p.k, p.n));
  auto c = op.get_destination_cooperative_tensor<decltype(tx), decltype(tw.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0.0f;

  Ink2X4 xc = ink2_x32_load(x, m0, p.m, p.k, 0u, t);
  for (uint k0 = 0u; k0 < p.k; k0 += TK) {
    ink2_x32_store(xs, xc, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + TK < p.k) xc = ink2_x32_load(x, m0, p.m, p.k, k0 + TK, t);
    auto wb = tw.slice(k0, n0);
    op.run(tx, wb, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = n0 + at[0], row = m0 + at[1];
      if (row < p.m && col < p.n)
        y[(ulong)row * p.ldy + col] = p.round ? bf(c[i]) : c[i];
    }
}
