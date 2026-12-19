// Metal 4.1 compute kernels for Qwen4-35B-A3B (`qwen4_moe`).
//
// Reuses shared number formats (`bf`, `bf16f`, `bf16x4`, `fp8`, `fp8x4`,
// `sigm`, `group_topk`) from `formats.metal` and `kernels.metal`, dense BF16
// GEMV/GEMM (`mv_bf16`, `mvm_bf16`, `mm_bf16`) from `kernels.metal`, and
// Qwen3-VL vision kernels (`minimax_h3_vision.metal`).

// Qwen4-35B-A3B model dimensions and KV page geometry.
constant constexpr uint Q4_HIDDEN = 2048u;
constant constexpr uint Q4_HC = 4u;
constant constexpr uint Q4_HC_HIDDEN = Q4_HIDDEN * Q4_HC;
constant constexpr uint Q4_HC_RANK = 256u;
constant constexpr uint Q4_GDN_KH = 16u;
constant constexpr uint Q4_GDN_VH = 32u;
constant constexpr uint Q4_GDN_HD = 128u;
constant constexpr uint Q4_GDN_K_DIM = Q4_GDN_KH * Q4_GDN_HD;
constant constexpr uint Q4_GDN_V_DIM = Q4_GDN_VH * Q4_GDN_HD;
constant constexpr uint Q4_GDN_CONV_DIM = Q4_GDN_K_DIM * 2u + Q4_GDN_V_DIM;
constant constexpr uint Q4_GDN_CONV_K = 4u;
constant constexpr uint Q4_GDN_STATE_K = Q4_GDN_CONV_K - 1u;
constant constexpr uint Q4_GDN_CHUNK = 64u;
constant constexpr uint Q4_ATTN_QH = 16u;
constant constexpr uint Q4_ATTN_KVH = 2u;
constant constexpr uint Q4_ATTN_GQA = Q4_ATTN_QH / Q4_ATTN_KVH;
constant constexpr uint Q4_ATTN_HD = 256u;
constant constexpr uint Q4_ROPE_DIM = 64u;
constant constexpr uint Q4_ROPE_HALF = Q4_ROPE_DIM / 2u;
constant constexpr uint Q4_MROPE_H_LIMIT = 11u * 3u;
constant constexpr uint Q4_MROPE_W_LIMIT = 10u * 3u;
constant constexpr uint Q4_IDX_QH = 4u;
constant constexpr uint Q4_IDX_HD = 128u;
constant constexpr uint Q4_IDX_GROUP = 4u;
constant constexpr uint Q4_IDX_BUDGET_GROUPS = 512u;
constant constexpr uint Q4_EXPERTS = 256u;
constant constexpr uint Q4_TOPK = 8u;
constant constexpr uint Q4_MOE_INTER = 512u;
constant constexpr uint Q4_FP8_BLK = 128u;
constant constexpr float Q4_FP8_UNSCALE = 256.0f;
constant constexpr uint Q4_PLE_CONV_K = 4u;
constant constexpr uint Q4_PLE_CONV_D = 3u;
constant constexpr uint Q4_PLE_STATE_LEN = (Q4_PLE_CONV_K - 1u) * Q4_PLE_CONV_D;
constant constexpr uint Q4_KV_PAGE_SHIFT = 8u;
constant constexpr uint Q4_KV_PAGE_TOKENS = 1u << Q4_KV_PAGE_SHIFT;
constant constexpr uint Q4_KV_PAGE_MASK = Q4_KV_PAGE_TOKENS - 1u;
constant constexpr uint Q4_KV_PAGE_GROUPS_SHIFT = Q4_KV_PAGE_SHIFT - 2u;
constant constexpr uint Q4_KV_PAGE_GROUPS_MASK = (1u << Q4_KV_PAGE_GROUPS_SHIFT) - 1u;
constant constexpr uint Q4_KV_V_OFF = Q4_KV_PAGE_TOKENS * Q4_ATTN_KVH * Q4_ATTN_HD;
constant constexpr uint Q4_KV_IK_OFF = Q4_KV_V_OFF * 2u;
// Packed FP8 E4M3 KV page geometry (280,576 B raw, rounded to 18 x 16 KiB GPU pages):
// 128 KiB 256-byte-aligned K codes, 128 KiB 256-byte-aligned V codes,
// 16 KiB BF16 IK, and 2 KiB L1-resident half2(k_scale, v_scale) per-head scales.
constant constexpr uint Q4_KV_FP8_ROW_BYTES = Q4_ATTN_KVH * Q4_ATTN_HD;
constant constexpr uint Q4_KV_FP8_V_BYTE_OFF = Q4_KV_PAGE_TOKENS * Q4_KV_FP8_ROW_BYTES;
constant constexpr uint Q4_KV_FP8_IK_BYTE_OFF = Q4_KV_FP8_V_BYTE_OFF * 2u;
constant constexpr uint Q4_KV_FP8_IK_BF_OFF = Q4_KV_FP8_IK_BYTE_OFF / 2u;
constant constexpr uint Q4_KV_FP8_SCALES_BYTE_OFF =
    Q4_KV_FP8_IK_BYTE_OFF + (Q4_KV_PAGE_TOKENS / Q4_IDX_GROUP) * Q4_IDX_HD * 2u;
constant constexpr uint Q4_KV_FP8_LOAD_WORDS = Q4_ATTN_HD / 4u;
// Bit layout and range constants for finite FP8 E4M3 KV quantization.
constant constexpr uint Q4_FP8_SIGN_SHIFT = 24u;
constant constexpr uint Q4_FP8_SIGN_MASK = 0x80u;
constant constexpr uint Q4_FP8_MAX_CODE = 0x7Eu;
constant constexpr uint Q4_FP8_EXP_BIAS = 7u;
constant constexpr uint Q4_FP8_MANT_BITS = 3u;
constant constexpr uint Q4_FP8_MANT_BASE = 8u;
constant constexpr uint Q4_F32_EXP_SHIFT = 23u;
constant constexpr uint Q4_F32_EXP_MASK = 0xFFu;
constant constexpr uint Q4_F32_EXP_BIAS = 127u;
constant constexpr float Q4_FP8_KV_SCALE = 256.0f;                 // cancels raw E4M3 2^-8 factor
constant constexpr float Q4_FP8_MAX_VAL = 448.0f;                  // largest finite E4M3 magnitude
constant constexpr float Q4_FP8_MIN_NORMAL = 0.015625f;            // 2^-6 smallest normal E4M3
constant constexpr float Q4_FP8_SUBNORMAL_INV = 512.0f;            // 2^9 subnormal quantum reciprocal
constant constexpr float Q4_FP8_SCALE_RATIO = 256.0f / 448.0f;     // (1 / 448) * 256
constant constexpr float Q4_HALF_MIN_NORMAL = 6.103515625e-5f;     // 2^-14 smallest normal FP16
constant constexpr float Q4_HALF_MAX_VAL = 65504.0f;               // largest finite FP16 magnitude
constant constexpr uint Q4_SIMD = 32u;
constant constexpr uint Q4_RADIX_BINS = 256u;
constant constexpr uint Q4_MOE_MM_TILE = 64u;

// Numerically stable softplus matching `torch.nn.functional.softplus`.
inline float q4_softplus(float x) {
  return x > 20.0f ? x : log1p_(exp(x));
}

// SiLU activation `x * sigmoid(x)`.
inline float q4_silu(float x) {
  return x * sigm(x);
}

// Threadgroup sum across up to 8 simdgroups (`nt` threads, power of 32).
inline float q4_tg_sum(float v, threadgroup float *tmp, uint t, uint nt) {
  v = simd_sum(v);
  uint lane = t & 31u, sg = t >> 5u;
  if (lane == 0u) tmp[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  if (sg == 0u) {
    uint nsg = nt >> 5u;
    total = simd_sum(lane < nsg ? tmp[lane] : 0.0f);
    if (lane == 0u) tmp[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tmp[0];
}

// Threadgroup pairwise max across up to 8 simdgroups (`nt` threads, power of 32).
inline float2 q4_tg_max2(float a, float b, threadgroup float2 *tmp, uint t, uint nt) {
  a = simd_max(a);
  b = simd_max(b);
  uint lane = t & 31u, sg = t >> 5u;
  if (lane == 0u) tmp[sg] = float2(a, b);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    uint nsg = nt >> 5u;
    float2 cur = lane < nsg ? tmp[lane] : float2(0.0f);
    float ma = simd_max(cur.x);
    float mb = simd_max(cur.y);
    if (lane == 0u) tmp[0] = float2(ma, mb);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tmp[0];
}

// Encodes one float into a finite FP8 E4M3 byte with round-to-nearest-even,
// clamped to [-448, 448] so NaN codes are never emitted.
inline uchar q4_fp8_encode(float v) {
  uint sign = (as_type<uint>(v) >> Q4_FP8_SIGN_SHIFT) & Q4_FP8_SIGN_MASK;
  float a = min(fabs(v), Q4_FP8_MAX_VAL);
  if (a < Q4_FP8_MIN_NORMAL) return uchar(sign | uint(rint(a * Q4_FP8_SUBNORMAL_INV)));
  int e = int((as_type<uint>(a) >> Q4_F32_EXP_SHIFT) & Q4_F32_EXP_MASK) - int(Q4_F32_EXP_BIAS);
  float scaled = a * as_type<float>(uint(int(Q4_FP8_MANT_BITS) - e + int(Q4_F32_EXP_BIAS)) << Q4_F32_EXP_SHIFT);
  uint q = uint(rint(scaled));
  uint code = (uint(e + int(Q4_FP8_EXP_BIAS)) << Q4_FP8_MANT_BITS) + (q - Q4_FP8_MANT_BASE);
  return uchar(sign | min(code, Q4_FP8_MAX_CODE));
}

// Computes the FP16 per-head scale (multiplied by 256 to cancel the raw E4M3
// 2^-8 shift) from a head's maximum absolute magnitude.
inline half q4_fp8_head_scale256(float amax) {
  if (!(amax > 0.0f)) return half(0.0f);
  return half(clamp(amax * Q4_FP8_SCALE_RATIO, Q4_HALF_MIN_NORMAL, Q4_HALF_MAX_VAL));
}

// Decodes four packed unscaled FP8 E4M3 codes (true values times 2^-8) into exact half4.
inline half4 q4_fp8x4_raw_h(uint u) {
  ushort4 b = ushort4(u & 0xFFu, (u >> 8u) & 0xFFu, (u >> 16u) & 0xFFu, u >> 24u);
  return as_type<half4>(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8));
}

// Computes interleaved 3D M-RoPE angle for frequency index `fi` in `0..32`
// matching `mrope_section = [11, 11, 10]` in `Qwen4MoeTextRotaryEmbedding`.
inline float q4_mrope_pos_for_freq(int4 mpos, uint fi) {
  uint rem = fi % 3u;
  if (rem == 1u && fi < Q4_MROPE_H_LIMIT) return float(mpos.y);
  if (rem == 2u && fi < Q4_MROPE_W_LIMIT) return float(mpos.z);
  return float(mpos.x);
}

// ---- parameter structs ----

struct Q4EmbedParam {
  uint rows;
  uint dim;
  uint hc;
};

struct Q4VisionScatterParam {
  uint count;
  uint dim;
  uint hc;
};

struct Q4NormParam {
  uint rows;
  uint group_size;
  uint groups;
  float eps;
};

struct Q4HcScaleParam {
  uint rows;
  uint rank;
  uint hc;
  uint has_inject;
};

struct Q4HcMixParam {
  uint rows;
  uint dim;
  uint hc;
};

struct Q4PleDequantParam {
  uint count;
  float scale;
};

struct Q4PleGateParam {
  uint rows;
  uint dim;
  uint hc;
};

struct Q4PleConvParam {
  uint rows;
  uint channels;
  uint is_batch;
  uint write_state;
};

struct Q4GdnConvParam {
  uint rows;
  uint channels;
  uint is_batch;
  uint write_state;
};

struct Q4GdnDecodeParam {
  uint rows;
  uint write_state;
};

struct Q4GdnVerifyParam {
  uint rows;
  uint write_state;
};

struct Q4GdnChunkParam {
  uint seq_len;
  uint num_chunks;
  uint write_state;
};

struct Q4GdnNormParam {
  uint rows;
  float eps;
};

struct Q4QsaStoreParam {
  uint rows;
  uint is_batch;
  float eps;
  uint write_kv;
};

struct Q4IdxPrepParam {
  uint rows;
  uint is_batch;
  float eps;
  uint write_tail;
  uint ik_bf_off;
};

struct Q4IdxScoreParam {
  uint rows;
  uint max_groups;
  uint is_batch;
  uint ik_bf_off;
};

struct Q4IdxTopkParam {
  uint rows;
  uint score_stride;
  uint is_batch;
};

struct Q4AttendDecodeParam {
  uint rows;
  uint nparts;
  uint is_batch;
  uint has_sel;
};

struct Q4AttendPrefillParam {
  uint rows;
  uint start_pos;
  uint use_sparse;
};

struct Q4RouteParam {
  uint rows;
};

struct Q4ExpertAddr {
  device const uchar *w_gate;
  device const float *s_gate;
  device const uchar *w_up;
  device const float *s_up;
  device const uchar *w_down;
  device const float *s_down;
  float4 factor; // NVFP4 activation scale times weight scale, gate/up/down.
};

struct Q4MoeMvParam {
  uint rows;
  uint has_shared;
  uint has_inject;
};

struct Q4MoeTile {
  uint expert;
  uint start;
  uint count;
  uint pad;
};

struct Q4MoeMmParam {
  uint ntiles;
  uint n;
  uint k;
};

struct Q4MoeCombineParam {
  uint rows;
  uint dim;
  uint hc;
};

struct Q4MtpCombineParam {
  uint rows;
  uint dim;
  uint hc;
};

// ---- embeddings and norms ----

// Copies BF16 token embeddings into `hc` repeated FP32 residual streams.
// Negative token ids write zeros (populated by `q4_scatter_vision`).
// Grid: (ceil(dim / 256), rows), threadgroup: 256.
kernel void q4_embed_repeat(device const ushort *table [[buffer(0)]],
                            device const int *tokens [[buffer(1)]],
                            device float *out [[buffer(2)]],
                            constant Q4EmbedParam &p [[buffer(3)]],
                            uint2 g [[thread_position_in_grid]]) {
  uint d = g.x, row = g.y;
  if (d >= p.dim || row >= p.rows) return;
  int tok = tokens[row];
  float v = tok >= 0 ? bf16f(table[(ulong)uint(tok) * p.dim + d]) : 0.0f;
  ulong base = (ulong)row * (p.dim * p.hc);
  for (uint s = 0u; s < p.hc; s++) {
    out[base + (ulong)s * p.dim + d] = v;
  }
}

// Writes BF16 vision feature rows into target prompt rows across all `hc` streams.
// Grid: (ceil(dim / 256), count), threadgroup: 256.
kernel void q4_scatter_vision(device const ushort *vis_rows [[buffer(0)]],
                              device const uint *dst_rows [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              constant Q4VisionScatterParam &p [[buffer(3)]],
                              uint2 g [[thread_position_in_grid]]) {
  uint d = g.x, idx = g.y;
  if (d >= p.dim || idx >= p.count) return;
  float v = bf16f(vis_rows[(ulong)idx * p.dim + d]);
  ulong base = (ulong)dst_rows[idx] * (p.dim * p.hc);
  for (uint s = 0u; s < p.hc; s++) {
    out[base + (ulong)s * p.dim + d] = v;
  }
}

// Zero-centered grouped RMSNorm: `bf(norm(x) * (1.0 + w))`.
// Grid: (groups, rows), threadgroup: 256.
kernel void q4_rmsnorm_grouped(device const float *x [[buffer(0)]],
                               device const ushort *w [[buffer(1)]],
                               device float *y [[buffer(2)]],
                               constant Q4NormParam &p [[buffer(3)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[8];
  uint grp = tg.x, row = tg.y;
  if (grp >= p.groups || row >= p.rows) return;
  uint total = p.groups * p.group_size;
  ulong base = (ulong)row * total + (ulong)grp * p.group_size;
  ulong wbase = (ulong)grp * p.group_size;
  float sq = 0.0f;
  for (uint d = t; d < p.group_size; d += 256u) {
    float v = x[base + d];
    sq += v * v;
  }
  float inv = rsqrt(q4_tg_sum(sq, tmp, t, 256u) / float(p.group_size) + p.eps);
  for (uint d = t; d < p.group_size; d += 256u) {
    float scale = 1.0f + bf16f(w[wbase + d]);
    y[base + d] = bf(x[base + d] * inv * scale);
  }
}

// ---- hyper-connections ----

// Applies `bf(silu(down / hc))` in place and optional `bf(2 * sigmoid(inj / hc))`.
// Grid: (ceil(rank / 64), rows), threadgroup: 64.
kernel void q4_hc_silu_scale(device float *down [[buffer(0)]],
                             device float *inj [[buffer(1)]],
                             constant Q4HcScaleParam &p [[buffer(2)]],
                             uint2 g [[thread_position_in_grid]]) {
  uint d = g.x, row = g.y;
  if (row >= p.rows) return;
  float inv_hc = 1.0f / float(p.hc);
  if (d < p.rank) {
    ulong idx = (ulong)row * p.rank + d;
    down[idx] = bf(q4_silu(bf(down[idx] * inv_hc)));
  }
  if (p.has_inject != 0u && d < p.hc) {
    ulong idx = (ulong)row * p.hc + d;
    inj[idx] = bf(2.0f * sigm(bf(inj[idx] * inv_hc)));
  }
}

// Fused decode/small-batch `input_mix_weight_up @ down + sigmoid + mean(w * hn)`.
// Avoids writing `[rows, 8192]` to DRAM for `rows <= 8`.
// Grid: (ceil(dim / 32), rows), threadgroup: 256 (8 simdgroups).
kernel void q4_hc_up_mix_mv(device const ushort *w_up [[buffer(0)]],
                            device const float *down [[buffer(1)]],
                            device const float *hn [[buffer(2)]],
                            device float *mixed [[buffer(3)]],
                            constant Q4HcMixParam &p [[buffer(4)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  uint row = tg.y;
  if (row >= p.rows) return;
  uint d0 = (tg.x * 8u + sg) * 4u;
  if (d0 >= p.dim) return;
  device const float4 *xr = (device const float4 *)(down + (ulong)row * Q4_HC_RANK);
  float4 sum_m = float4(0.0f);
  constexpr uint chunks = Q4_HC_RANK / 8u;  // 32 chunks -> 1 iteration per lane!
  float4 x0 = xr[2u * lane];
  float4 x1 = xr[2u * lane + 1u];
  for (uint s = 0u; s < p.hc; s++) {
    ulong wr_base = ((ulong)s * p.dim + d0) * Q4_HC_RANK;
    device const uint4 *wr = (device const uint4 *)(w_up + wr_base);
    float4 acc = float4(0.0f);
#pragma unroll
    for (uint r = 0u; r < 4u; r++) {
      uint4 q = wr[r * chunks + lane];
      float4 prod = bf16x4(q.xy) * x0 + bf16x4(q.zw) * x1;
      acc[r] = prod.x + prod.y + prod.z + prod.w;
    }
    acc = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
    if (lane < 4u && d0 + lane < p.dim) {
      float gate = bf(sigm(bf(acc[lane])));
      float hv = hn[(ulong)row * (p.dim * p.hc) + (ulong)s * p.dim + d0 + lane];
      sum_m[lane] += bf(gate * hv);
    }
  }
  if (lane < 4u && d0 + lane < p.dim) {
    mixed[(ulong)row * p.dim + d0 + lane] = bf(sum_m[lane] / float(p.hc));
  }
}

// Prefill mix reduction: `mixed[r, d] = mean_s(sigmoid(up[r, s, d]) * hn[r, s, d])`.
// Grid: (ceil(dim / 256), rows), threadgroup: 256.
kernel void q4_hc_mix_mean(device const float *up [[buffer(0)]],
                           device const float *hn [[buffer(1)]],
                           device float *mixed [[buffer(2)]],
                           constant Q4HcMixParam &p [[buffer(3)]],
                           uint2 g [[thread_position_in_grid]]) {
  uint d = g.x, row = g.y;
  if (d >= p.dim || row >= p.rows) return;
  ulong base = (ulong)row * (p.dim * p.hc) + d;
  float acc = 0.0f;
  for (uint s = 0u; s < p.hc; s++) {
    ulong idx = base + (ulong)s * p.dim;
    float w = bf(sigm(up[idx]));
    acc += bf(w * hn[idx]);
  }
  mixed[(ulong)row * p.dim + d] = bf(acc / float(p.hc));
}

// Residual injection across `hc` streams: `h[r, s, d] += block_out[r, d] * inj[r, s]`.
// Grid: (ceil(dim / 256), rows), threadgroup: 256.
kernel void q4_hc_inject_add(device float *h [[buffer(0)]],
                             device const float *block_out [[buffer(1)]],
                             device const float *inj [[buffer(2)]],
                             constant Q4HcMixParam &p [[buffer(3)]],
                             uint2 g [[thread_position_in_grid]]) {
  uint d = g.x, row = g.y;
  if (d >= p.dim || row >= p.rows) return;
  float y = block_out[(ulong)row * p.dim + d];
  ulong hbase = (ulong)row * (p.dim * p.hc) + d;
  ulong ibase = (ulong)row * p.hc;
  for (uint s = 0u; s < p.hc; s++) {
    h[hbase + (ulong)s * p.dim] = bf(h[hbase + (ulong)s * p.dim] + bf(y * inj[ibase + s]));
  }
}

// ---- PLE (per-layer n-gram embedding) ----

// Dequantizes gathered FP8 E4M3 PLE rows by scalar `scale` into BF16-rounded FP32.
// Grid: ceil(count / 256), threadgroup: 256.
kernel void q4_ple_dequant(device const uchar *codes [[buffer(0)]],
                           device float *out [[buffer(1)]],
                           constant Q4PleDequantParam &p [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= p.count) return;
  out[i] = bf(fp8(codes[i]) * p.scale);
}

// Computes signed-sqrt gated PLE values per hyper-connection stream.
// Grid: (hc, rows), threadgroup: 256.
kernel void q4_ple_gate(device const float *key_norm [[buffer(0)]],
                        device const float *query_norm [[buffer(1)]],
                        device const float *value [[buffer(2)]],
                        device float *gated [[buffer(3)]],
                        constant Q4PleGateParam &p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[8];
  uint s = tg.x, row = tg.y;
  if (s >= p.hc || row >= p.rows) return;
  ulong base = (ulong)row * (p.hc * p.dim) + (ulong)s * p.dim;
  ulong vbase = (ulong)row * p.dim;
  float dot = 0.0f;
  for (uint d = t; d < p.dim; d += 256u) {
    dot += key_norm[base + d] * query_norm[base + d];
  }
  float g = q4_tg_sum(dot, tmp, t, 256u) * rsqrt(float(p.dim));
  float sgn = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
  float gs = sigm(sqrt(max(fabs(g), 1e-6f)) * sgn);
  for (uint d = t; d < p.dim; d += 256u) {
    gated[base + d] = bf(gs * value[vbase + d]);
  }
}

// Dilated causal depthwise conv1d (`k=4, dilation=3, state_len=9`) + SiLU +
// residual add into `h`: `h += gated + silu(conv(gated_norm))`.
// `state_ptrs` holds `rows` pointers when `is_batch != 0`, or 1 pointer otherwise.
// State layout per sequence: `[9, channels]` bfloat (oldest row 0 .. newest row 8).
// Grid: ceil(channels / 256), (is_batch ? rows : 1); threadgroup: 256.
kernel void q4_ple_conv_add(device float *h [[buffer(0)]],
                            device const float *gated [[buffer(1)]],
                            device const float *gated_norm [[buffer(2)]],
                            device const ushort *weight [[buffer(3)]],
                            device const ulong *state_ptrs [[buffer(4)]],
                            constant Q4PleConvParam &p [[buffer(5)]],
                            uint2 g [[thread_position_in_grid]]) {
  uint c = g.x;
  if (c >= p.channels) return;
  float w0 = bf16f(weight[c * Q4_PLE_CONV_K + 0u]);
  float w1 = bf16f(weight[c * Q4_PLE_CONV_K + 1u]);
  float w2 = bf16f(weight[c * Q4_PLE_CONV_K + 2u]);
  float w3 = bf16f(weight[c * Q4_PLE_CONV_K + 3u]);

  if (p.is_batch != 0u) {
    uint row = g.y;
    if (row >= p.rows) return;
    device bfloat *st = (device bfloat *)state_ptrs[row];
    float hist[Q4_PLE_STATE_LEN];
    for (uint i = 0u; i < Q4_PLE_STATE_LEN; i++) {
      hist[i] = float(st[(ulong)i * p.channels + c]);
    }
    ulong idx = (ulong)row * p.channels + c;
    float cur = gated_norm[idx];
    // Taps at offsets -9 (hist[0]), -6 (hist[3]), -3 (hist[6]), 0 (cur).
    float acc = w0 * hist[0] + w1 * hist[3] + w2 * hist[6] + w3 * cur;
    float cv = bf(q4_silu(bf(acc)));
    h[idx] = bf(h[idx] + bf(gated[idx] + cv));
    if (p.write_state != 0u) {
      for (uint i = 0u; i + 1u < Q4_PLE_STATE_LEN; i++) {
        st[(ulong)i * p.channels + c] = bfloat(hist[i + 1u]);
      }
      st[(ulong)(Q4_PLE_STATE_LEN - 1u) * p.channels + c] = bfloat(cur);
    }
    return;
  }

  device bfloat *st = (device bfloat *)state_ptrs[0];
  float hist[Q4_PLE_STATE_LEN];
  for (uint i = 0u; i < Q4_PLE_STATE_LEN; i++) {
    hist[i] = float(st[(ulong)i * p.channels + c]);
  }
  for (uint row = 0u; row < p.rows; row++) {
    ulong idx = (ulong)row * p.channels + c;
    float cur = gated_norm[idx];
    float x0 = row >= 9u ? gated_norm[(ulong)(row - 9u) * p.channels + c] : hist[row];
    float x1 = row >= 6u ? gated_norm[(ulong)(row - 6u) * p.channels + c] : hist[row + 3u];
    float x2 = row >= 3u ? gated_norm[(ulong)(row - 3u) * p.channels + c] : hist[row + 6u];
    float acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * cur;
    float cv = bf(q4_silu(bf(acc)));
    h[idx] = bf(h[idx] + bf(gated[idx] + cv));
  }
  if (p.write_state != 0u) {
    for (uint i = 0u; i < Q4_PLE_STATE_LEN; i++) {
      int src = int(p.rows) - int(Q4_PLE_STATE_LEN) + int(i);
      float val = src >= 0 ? gated_norm[(ulong)uint(src) * p.channels + c]
                           : hist[uint(int(Q4_PLE_STATE_LEN) + src)];
      st[(ulong)i * p.channels + c] = bfloat(val);
    }
  }
}

// ---- Gated DeltaNet (linear attention) ----

// Causal depthwise conv1d (`k=4, dilation=1, state_len=3`) + SiLU.
// Reads `qkv_in [rows, channels]` and writes `qkv_out [rows, channels]`.
// State layout per sequence: `[3, channels]` bfloat (oldest 0 .. newest 2).
// Grid: (ceil(channels / 256), is_batch ? rows : 1), threadgroup: 256.
kernel void q4_gdn_conv_silu(device const float *qkv_in [[buffer(0)]],
                             device float *qkv_out [[buffer(1)]],
                             device const ushort *weight [[buffer(2)]],
                             device const ulong *state_ptrs [[buffer(3)]],
                             constant Q4GdnConvParam &p [[buffer(4)]],
                             uint2 g [[thread_position_in_grid]]) {
  uint c = g.x;
  if (c >= p.channels) return;
  float w0 = bf16f(weight[c * Q4_GDN_CONV_K + 0u]);
  float w1 = bf16f(weight[c * Q4_GDN_CONV_K + 1u]);
  float w2 = bf16f(weight[c * Q4_GDN_CONV_K + 2u]);
  float w3 = bf16f(weight[c * Q4_GDN_CONV_K + 3u]);

  if (p.is_batch != 0u) {
    uint row = g.y;
    if (row >= p.rows) return;
    device bfloat *st = (device bfloat *)state_ptrs[row];
    float h0 = float(st[c]);
    float h1 = float(st[p.channels + c]);
    float h2 = float(st[2u * p.channels + c]);
    ulong idx = (ulong)row * p.channels + c;
    float cur = qkv_in[idx];
    float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
    qkv_out[idx] = bf(q4_silu(bf(acc)));
    if (p.write_state != 0u) {
      st[c] = bfloat(h1);
      st[p.channels + c] = bfloat(h2);
      st[2u * p.channels + c] = bfloat(cur);
    }
    return;
  }

  device bfloat *st = (device bfloat *)state_ptrs[0];
  float h0 = float(st[c]);
  float h1 = float(st[p.channels + c]);
  float h2 = float(st[2u * p.channels + c]);
  for (uint row = 0u; row < p.rows; row++) {
    ulong idx = (ulong)row * p.channels + c;
    float cur = qkv_in[idx];
    float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
    qkv_out[idx] = bf(q4_silu(bf(acc)));
    h0 = h1;
    h1 = h2;
    h2 = cur;
  }
  if (p.write_state != 0u) {
    st[c] = bfloat(h0);
    st[p.channels + c] = bfloat(h1);
    st[2u * p.channels + c] = bfloat(h2);
  }
}

// Single-pass batched Gated DeltaNet recurrent step (1 token per sequence).
// State `S` per sequence: `[32, 128, 128]` float (`[v_head, k_dim, v_dim]`).
// Each threadgroup handles 1 `(row, v_head, v_tile)` with 32 contiguous V cols,
// keeping all 32 K-rows per thread in registers (1 coalesced read + 1 write).
// Grid: (32 * 4, rows), threadgroup: 128 (4 simdgroups of 32).
kernel void q4_gdn_recurrent_decode(device const float *qkv [[buffer(0)]],
                                    device const float *a_in [[buffer(1)]],
                                    device const float *b_in [[buffer(2)]],
                                    device const ushort *a_log [[buffer(3)]],
                                    device const ushort *dt_bias [[buffer(4)]],
                                    device const ulong *state_ptrs [[buffer(5)]],
                                    device float *out [[buffer(6)]],
                                    constant Q4GdnDecodeParam &p [[buffer(7)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[Q4_GDN_HD];
  threadgroup float ks[Q4_GDN_HD];
  threadgroup float red_kv[4u * 32u];
  threadgroup float red_out[4u * 32u];
  threadgroup float norm_tmp[4];

  uint row = tg.y;
  if (row >= p.rows) return;
  uint vh = tg.x >> 2u;
  uint v0 = (tg.x & 3u) * 32u;
  uint kh = vh >> 1u;  // repeat_interleave(2): 16 K heads -> 32 V heads.
  uint t = sg * 32u + lane;

  device const float *qrow = qkv + (ulong)row * Q4_GDN_CONV_DIM;
  float qv = qrow[kh * Q4_GDN_HD + t];
  float kv = qrow[Q4_GDN_K_DIM + kh * Q4_GDN_HD + t];
  float qsq = simd_sum(qv * qv);
  if (lane == 0u) norm_tmp[sg] = qsq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q_inv = rsqrt((norm_tmp[0] + norm_tmp[1] + norm_tmp[2] + norm_tmp[3]) + 1e-6f) *
                rsqrt(float(Q4_GDN_HD));
  qs[t] = qv * q_inv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float ksq = simd_sum(kv * kv);
  if (lane == 0u) norm_tmp[sg] = ksq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float k_inv = rsqrt((norm_tmp[0] + norm_tmp[1] + norm_tmp[2] + norm_tmp[3]) + 1e-6f);
  ks[t] = kv * k_inv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float beta = sigm(b_in[(ulong)row * Q4_GDN_VH + vh]);
  float aval = a_in[(ulong)row * Q4_GDN_VH + vh] + bf16f(dt_bias[vh]);
  float decay = exp(-exp(bf16f(a_log[vh])) * q4_softplus(aval));

  device float *sh = ((device float *)state_ptrs[row]) + (ulong)vh * (Q4_GDN_HD * Q4_GDN_HD);
  uint vc = v0 + lane;

  float s_reg[32];
  float kv_part = 0.0f;
  for (uint r = 0u; r < 32u; r++) {
    uint kr = sg + r * 4u;
    float sv = sh[kr * Q4_GDN_HD + vc] * decay;
    s_reg[r] = sv;
    kv_part += sv * ks[kr];
  }
  red_kv[sg * 32u + lane] = kv_part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float kv_mem = red_kv[lane] + red_kv[32u + lane] + red_kv[64u + lane] + red_kv[96u + lane];
  float v_cur = qrow[Q4_GDN_K_DIM * 2u + vh * Q4_GDN_HD + vc];
  float delta = (v_cur - kv_mem) * beta;

  float out_part = 0.0f;
  for (uint r = 0u; r < 32u; r++) {
    uint kr = sg + r * 4u;
    float sv = s_reg[r] + ks[kr] * delta;
    if (p.write_state != 0u) {
      sh[kr * Q4_GDN_HD + vc] = sv;
    }
    out_part += sv * qs[kr];
  }
  red_out[sg * 32u + lane] = out_part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float oy = red_out[lane] + red_out[32u + lane] + red_out[64u + lane] + red_out[96u + lane];
    out[(ulong)row * Q4_GDN_V_DIM + vh * Q4_GDN_HD + vc] = bf(oy);
  }
}

// Single-sequence sequential Gated DeltaNet scan keeping `S` in registers
// across `p.rows` steps (used for speculative verification and short replays).
// Grid: (32 * 4, 1), threadgroup: 128.
kernel void q4_gdn_recurrent_seq(device const float *qkv [[buffer(0)]],
                                 device const float *a_in [[buffer(1)]],
                                 device const float *b_in [[buffer(2)]],
                                 device const ushort *a_log [[buffer(3)]],
                                 device const ushort *dt_bias [[buffer(4)]],
                                 device float *state [[buffer(5)]],
                                 device float *out [[buffer(6)]],
                                 constant Q4GdnVerifyParam &p [[buffer(7)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[Q4_GDN_HD];
  threadgroup float ks[Q4_GDN_HD];
  threadgroup float red_kv[4u * 32u];
  threadgroup float red_out[4u * 32u];
  threadgroup float norm_tmp[4];

  uint vh = tg >> 2u;
  uint v0 = (tg & 3u) * 32u;
  uint kh = vh >> 1u;
  uint t = sg * 32u + lane;
  uint vc = v0 + lane;

  float a_neg_exp = -exp(bf16f(a_log[vh]));
  float dtb = bf16f(dt_bias[vh]);
  device float *sh = state + (ulong)vh * (Q4_GDN_HD * Q4_GDN_HD);

  float s_reg[32];
  for (uint r = 0u; r < 32u; r++) {
    uint kr = sg + r * 4u;
    s_reg[r] = sh[kr * Q4_GDN_HD + vc];
  }

  for (uint row = 0u; row < p.rows; row++) {
    device const float *qrow = qkv + (ulong)row * Q4_GDN_CONV_DIM;
    float qv = qrow[kh * Q4_GDN_HD + t];
    float kv = qrow[Q4_GDN_K_DIM + kh * Q4_GDN_HD + t];
    float qsq = simd_sum(qv * qv);
    if (lane == 0u) norm_tmp[sg] = qsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q_inv = rsqrt((norm_tmp[0] + norm_tmp[1] + norm_tmp[2] + norm_tmp[3]) + 1e-6f) *
                  rsqrt(float(Q4_GDN_HD));
    qs[t] = qv * q_inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ksq = simd_sum(kv * kv);
    if (lane == 0u) norm_tmp[sg] = ksq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float k_inv = rsqrt((norm_tmp[0] + norm_tmp[1] + norm_tmp[2] + norm_tmp[3]) + 1e-6f);
    ks[t] = kv * k_inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float beta = sigm(b_in[(ulong)row * Q4_GDN_VH + vh]);
    float decay = exp(a_neg_exp * q4_softplus(a_in[(ulong)row * Q4_GDN_VH + vh] + dtb));

    float kv_part = 0.0f;
    for (uint r = 0u; r < 32u; r++) {
      uint kr = sg + r * 4u;
      float sv = s_reg[r] * decay;
      s_reg[r] = sv;
      kv_part += sv * ks[kr];
    }
    red_kv[sg * 32u + lane] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kv_mem = red_kv[lane] + red_kv[32u + lane] + red_kv[64u + lane] + red_kv[96u + lane];
    float v_cur = qrow[Q4_GDN_K_DIM * 2u + vh * Q4_GDN_HD + vc];
    float delta = (v_cur - kv_mem) * beta;

    float out_part = 0.0f;
    for (uint r = 0u; r < 32u; r++) {
      uint kr = sg + r * 4u;
      float sv = s_reg[r] + ks[kr] * delta;
      s_reg[r] = sv;
      out_part += sv * qs[kr];
    }
    red_out[sg * 32u + lane] = out_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float oy = red_out[lane] + red_out[32u + lane] + red_out[64u + lane] + red_out[96u + lane];
      out[(ulong)row * Q4_GDN_V_DIM + vh * Q4_GDN_HD + vc] = bf(oy);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (p.write_state != 0u) {
    for (uint r = 0u; r < 32u; r++) {
      uint kr = sg + r * 4u;
      sh[kr * Q4_GDN_HD + vc] = s_reg[r];
    }
  }
}

// Chunked WY/UT Gated DeltaNet stage 1: per `(chunk, v_head)` computes
// normalized decayed Q/K, intra-chunk causal attention matrix, and forward-
// substituted `W = L^-1 (k_beta * exp(cum_g))` and `U = L^-1 v_beta` in FP32.
// Buffer shapes:
//   q_dec, k_dec, w_out, u_out: `[num_chunks, 32, 64, 128]` float
//   intra_out: `[num_chunks, 32, 64, 64]` float
//   cdecay_out: `[num_chunks, 32]` float
// Grid: (num_chunks, 32), threadgroup: 128.
kernel void q4_gdn_chunk_prep(device const float *qkv [[buffer(0)]],
                              device const float *a_in [[buffer(1)]],
                              device const float *b_in [[buffer(2)]],
                              device const ushort *a_log [[buffer(3)]],
                              device const ushort *dt_bias [[buffer(4)]],
                              device float *q_dec [[buffer(5)]],
                              device float *k_dec [[buffer(6)]],
                              device float *w_out [[buffer(7)]],
                              device float *u_out [[buffer(8)]],
                              device float *intra_out [[buffer(9)]],
                              device float *cdecay_out [[buffer(10)]],
                              constant Q4GdnChunkParam &p [[buffer(11)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]]) {
  threadgroup float cum_g[Q4_GDN_CHUNK];
  threadgroup float beta_s[Q4_GDN_CHUNK];
  threadgroup float a_inv[Q4_GDN_CHUNK * Q4_GDN_CHUNK];  // 16 KiB exact!
  threadgroup float tmp[4];

  uint ci = tg.x, vh = tg.y;
  if (ci >= p.num_chunks || vh >= Q4_GDN_VH) return;
  uint kh = vh >> 1u;
  uint row0 = ci * Q4_GDN_CHUNK;
  float a_neg_exp = -exp(bf16f(a_log[vh]));
  float dtb = bf16f(dt_bias[vh]);

  // Step 1: cumulative log decay and beta per position in chunk.
  if (t == 0u) {
    float run = 0.0f;
    for (uint i = 0u; i < Q4_GDN_CHUNK; i++) {
      uint r = row0 + i;
      if (r < p.seq_len) {
        float g = a_neg_exp * q4_softplus(a_in[(ulong)r * Q4_GDN_VH + vh] + dtb);
        run += g;
        beta_s[i] = sigm(b_in[(ulong)r * Q4_GDN_VH + vh]);
      } else {
        beta_s[i] = 0.0f;
      }
      cum_g[i] = run;
    }
    cdecay_out[(ulong)ci * Q4_GDN_VH + vh] = exp(run);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g_last = cum_g[Q4_GDN_CHUNK - 1u];

  ulong base_hd = ((ulong)ci * Q4_GDN_VH + vh) * (Q4_GDN_CHUNK * Q4_GDN_HD);
  ulong base_64 = ((ulong)ci * Q4_GDN_VH + vh) * (Q4_GDN_CHUNK * Q4_GDN_CHUNK);
  device float *qd = q_dec + base_hd;
  device float *kd = k_dec + base_hd;
  device float *wo = w_out + base_hd;
  device float *uo = u_out + base_hd;
  device float *io = intra_out + base_64;

  uint sg = t >> 5u, lane = t & 31u;
  const float q_scale = rsqrt(float(Q4_GDN_HD));

  // Step 2: L2-normalize Q and K, write temporary unit Q into `qd` and unit K into `kd`.
  for (uint i = 0u; i < Q4_GDN_CHUNK; i++) {
    uint r = row0 + i;
    float qv = 0.0f, kv = 0.0f, vv = 0.0f;
    if (r < p.seq_len) {
      device const float *qr = qkv + (ulong)r * Q4_GDN_CONV_DIM;
      qv = qr[kh * Q4_GDN_HD + t];
      kv = qr[Q4_GDN_K_DIM + kh * Q4_GDN_HD + t];
      vv = qr[Q4_GDN_K_DIM * 2u + vh * Q4_GDN_HD + t];
    }
    float qsq = simd_sum(qv * qv);
    if (lane == 0u) tmp[sg] = qsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qn = r < p.seq_len ? qv * rsqrt(tmp[0] + tmp[1] + tmp[2] + tmp[3] + 1e-6f) * q_scale : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ksq = simd_sum(kv * kv);
    if (lane == 0u) tmp[sg] = ksq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kn = r < p.seq_len ? kv * rsqrt(tmp[0] + tmp[1] + tmp[2] + tmp[3] + 1e-6f) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qd[i * Q4_GDN_HD + t] = qn;
    kd[i * Q4_GDN_HD + t] = kn;
    float b = beta_s[i];
    wo[i * Q4_GDN_HD + t] = kn * (b * exp(cum_g[i]));
    uo[i * Q4_GDN_HD + t] = vv * b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: build strictly-lower `-ut_system` in `a_inv` and lower `intra_attn` in `io`.
  for (uint idx = t; idx < Q4_GDN_CHUNK * Q4_GDN_CHUNK; idx += 128u) {
    uint i = idx >> 6u;
    uint j = idx & 63u;
    if (j > i) {
      a_inv[idx] = 0.0f;
      io[idx] = 0.0f;
    } else {
      float decay_ij = exp(cum_g[i] - cum_g[j]);
      float dq = 0.0f, dk = 0.0f;
      device const float4 *qi = (device const float4 *)(qd + i * Q4_GDN_HD);
      device const float4 *ki = (device const float4 *)(kd + i * Q4_GDN_HD);
      device const float4 *kj = (device const float4 *)(kd + j * Q4_GDN_HD);
      for (uint d4 = 0u; d4 < Q4_GDN_HD / 4u; d4++) {
        float4 kvj = kj[d4];
        dq += dot(qi[d4], kvj);
        if (j < i) dk += dot(ki[d4], kvj);
      }
      io[idx] = dq * decay_ij;
      a_inv[idx] = (j < i) ? -(dk * beta_s[i] * decay_ij) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4: invert unit lower triangular matrix `I - a_inv` in place.
  threadgroup float row_b[Q4_GDN_CHUNK];
  for (uint i = 1u; i < Q4_GDN_CHUNK; i++) {
    if (t < i) row_b[t] = a_inv[i * Q4_GDN_CHUNK + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < i) {
      float sum = row_b[t];
      for (uint k = t + 1u; k < i; k++) {
        sum += row_b[k] * a_inv[k * Q4_GDN_CHUNK + t];
      }
      a_inv[i * Q4_GDN_CHUNK + t] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t < Q4_GDN_CHUNK) {
    a_inv[t * Q4_GDN_CHUNK + t] = 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 5: apply `a_inv` (forward substitution) to column `t` of `wo` and `uo`,
  // and finalize chunk-boundary decays on `qd` and `kd`.
  float w_col[Q4_GDN_CHUNK];
  float u_col[Q4_GDN_CHUNK];
  for (uint i = 0u; i < Q4_GDN_CHUNK; i++) {
    w_col[i] = wo[i * Q4_GDN_HD + t];
    u_col[i] = uo[i * Q4_GDN_HD + t];
  }
  for (uint i = 0u; i < Q4_GDN_CHUNK; i++) {
    float ws = w_col[i];
    float us = u_col[i];
    for (uint j = 0u; j < i; j++) {
      float a = a_inv[i * Q4_GDN_CHUNK + j];
      ws += a * w_col[j];
      us += a * u_col[j];
    }
    wo[i * Q4_GDN_HD + t] = ws;
    uo[i * Q4_GDN_HD + t] = us;
    qd[i * Q4_GDN_HD + t] *= exp(cum_g[i]);
    kd[i * Q4_GDN_HD + t] *= exp(g_last - cum_g[i]);
  }
}

// Chunked WY/UT Gated DeltaNet stage 2: sequential scan across chunks per
// `(v_head, v_tile)` keeping `S [128, 32]` in threadgroup memory / registers.
// Grid: (32 * 4, 1), threadgroup: 128 (4 simdgroups of 32).
kernel void q4_gdn_chunk_scan(device const float *q_dec [[buffer(0)]],
                              device const float *k_dec [[buffer(1)]],
                              device const float *w_in [[buffer(2)]],
                              device const float *u_in [[buffer(3)]],
                              device const float *intra_in [[buffer(4)]],
                              device const float *cdecay [[buffer(5)]],
                              device float *state [[buffer(6)]],
                              device float *out [[buffer(7)]],
                              constant Q4GdnChunkParam &p [[buffer(8)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float v_new_s[Q4_GDN_CHUNK * 32u];  // 8 KiB
  threadgroup float s_tile[Q4_GDN_HD * 32u];      // 16 KiB

  uint vh = tg >> 2u;
  uint v0 = (tg & 3u) * 32u;
  uint vc = v0 + lane;
  device float *sh = state + (ulong)vh * (Q4_GDN_HD * Q4_GDN_HD);

  for (uint r = sg; r < Q4_GDN_HD; r += 4u) {
    s_tile[r * 32u + lane] = sh[r * Q4_GDN_HD + vc];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint ci = 0u; ci < p.num_chunks; ci++) {
    ulong base_hd = ((ulong)ci * Q4_GDN_VH + vh) * (Q4_GDN_CHUNK * Q4_GDN_HD);
    ulong base_64 = ((ulong)ci * Q4_GDN_VH + vh) * (Q4_GDN_CHUNK * Q4_GDN_CHUNK);
    device const float *qd = q_dec + base_hd;
    device const float *kd = k_dec + base_hd;
    device const float *wi = w_in + base_hd;
    device const float *ui = u_in + base_hd;
    device const float *io = intra_in + base_64;
    float cd = cdecay[(ulong)ci * Q4_GDN_VH + vh];

    // v_new[i, vc] = u[i, vc] - sum_k w[i, k] * S[k, vc]
    for (uint i = sg; i < Q4_GDN_CHUNK; i += 4u) {
      device const float *wr = wi + i * Q4_GDN_HD;
      float acc = 0.0f;
      for (uint k = 0u; k < Q4_GDN_HD; k++) {
        acc += wr[k] * s_tile[k * 32u + lane];
      }
      v_new_s[i * 32u + lane] = ui[i * Q4_GDN_HD + vc] - acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // out[row, vh, vc] = sum_k q_dec[i, k] * S[k, vc] + sum_{j<=i} intra[i, j] * v_new[j, vc]
    uint row0 = ci * Q4_GDN_CHUNK;
    for (uint i = sg; i < Q4_GDN_CHUNK; i += 4u) {
      uint r = row0 + i;
      if (r < p.seq_len) {
        device const float *qr = qd + i * Q4_GDN_HD;
        float inter = 0.0f;
        for (uint k = 0u; k < Q4_GDN_HD; k++) {
          inter += qr[k] * s_tile[k * 32u + lane];
        }
        device const float *ir = io + i * Q4_GDN_CHUNK;
        float intra = 0.0f;
        for (uint j = 0u; j <= i; j++) {
          intra += ir[j] * v_new_s[j * 32u + lane];
        }
        out[(ulong)r * Q4_GDN_V_DIM + vh * Q4_GDN_HD + vc] = bf(inter + intra);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S[k, vc] = S[k, vc] * chunk_decay + sum_i k_dec[i, k] * v_new[i, vc]
    for (uint k = sg; k < Q4_GDN_HD; k += 4u) {
      float upd = 0.0f;
      for (uint i = 0u; i < Q4_GDN_CHUNK; i++) {
        upd += kd[i * Q4_GDN_HD + k] * v_new_s[i * 32u + lane];
      }
      s_tile[k * 32u + lane] = s_tile[k * 32u + lane] * cd + upd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (p.write_state != 0u) {
    for (uint r = sg; r < Q4_GDN_HD; r += 4u) {
      sh[r * Q4_GDN_HD + vc] = s_tile[r * 32u + lane];
    }
  }
}

// Gated RMSNorm for Gated DeltaNet output: standard `weight` (not `1 + weight`)
// and `sigmoid(z)` output gate matching `output_gate_type = "sigmoid"`.
// Grid: (32, rows), threadgroup: 128.
kernel void q4_gdn_norm_sigmoid(device float *y [[buffer(0)]],
                                device const float *z [[buffer(1)]],
                                device const ushort *w [[buffer(2)]],
                                constant Q4GdnNormParam &p [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[4];
  uint vh = tg.x, row = tg.y;
  if (vh >= Q4_GDN_VH || row >= p.rows) return;
  ulong idx = (ulong)row * Q4_GDN_V_DIM + vh * Q4_GDN_HD + t;
  float v = y[idx];
  float sq = simd_sum(v * v);
  uint sg = t >> 5u, lane = t & 31u;
  if (lane == 0u) tmp[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((tmp[0] + tmp[1] + tmp[2] + tmp[3]) / float(Q4_GDN_HD) + p.eps);
  float normed = bf(v * inv);
  float scaled = bf(bf16f(w[t]) * normed);
  y[idx] = bf(scaled * sigm(z[idx]));
}

// ---- QSA (full sparse attention + block-4 indexer) ----

// Splits `q_proj` `[rows, 16, 512]` into Q (`[rows, 16, 256]` BF16) and gate
// (`[rows, 16, 256]` BF16), applies `(1 + w)` RMSNorm + partial interleaved 3D
// M-RoPE (`rotary_dim = 64`) to Q and K, and stores K/V into paged KV cache.
// `page_tables[s]` points to sequence `s`'s `ulong` page address array.
// Grid: (16 + 2, rows), threadgroup: 256.
kernel void q4_qsa_qk_store(device const float *qg_raw [[buffer(0)]],
                            device const float *k_raw [[buffer(1)]],
                            device const float *v_raw [[buffer(2)]],
                            device const ushort *q_norm_w [[buffer(3)]],
                            device const ushort *k_norm_w [[buffer(4)]],
                            device const float *inv_freq [[buffer(5)]],
                            device const int4 *mrope_pos [[buffer(6)]],
                            device const int *positions [[buffer(7)]],
                            device const ulong *page_tables [[buffer(8)]],
                            device bfloat *q_out [[buffer(9)]],
                            device bfloat *gate_out [[buffer(10)]],
                            constant Q4QsaStoreParam &p [[buffer(11)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[8];
  threadgroup float sh[Q4_ROPE_DIM];
  uint kind_h = tg.x, row = tg.y;
  if (row >= p.rows) return;
  int4 mpos = mrope_pos[row];

  if (kind_h < Q4_ATTN_QH) {
    uint h = kind_h;
    ulong src_base = (ulong)row * (Q4_ATTN_QH * Q4_ATTN_HD * 2u) + h * (Q4_ATTN_HD * 2u);
    float qv = qg_raw[src_base + t];
    float gv = qg_raw[src_base + Q4_ATTN_HD + t];
    float inv = rsqrt(q4_tg_sum(qv * qv, tmp, t, 256u) / float(Q4_ATTN_HD) + p.eps);
    float qn = bf(qv * inv * (1.0f + bf16f(q_norm_w[t])));
    if (t < Q4_ROPE_DIM) sh[t] = qn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qr = qn;
    if (t < Q4_ROPE_HALF) {
      float angle = q4_mrope_pos_for_freq(mpos, t) * inv_freq[t];
      float cs = bf(cos(angle)), sn = bf(sin(angle));
      qr = bf(sh[t] * cs - sh[t + Q4_ROPE_HALF] * sn);
    } else if (t < Q4_ROPE_DIM) {
      uint fi = t - Q4_ROPE_HALF;
      float angle = q4_mrope_pos_for_freq(mpos, fi) * inv_freq[fi];
      float cs = bf(cos(angle)), sn = bf(sin(angle));
      qr = bf(sh[t] * cs + sh[fi] * sn);
    }
    ulong dst_idx = (ulong)row * (Q4_ATTN_QH * Q4_ATTN_HD) + h * Q4_ATTN_HD + t;
    q_out[dst_idx] = bfloat(qr);
    gate_out[dst_idx] = bfloat(gv);
    return;
  }

  uint kvh = kind_h - Q4_ATTN_QH;
  if (kvh >= Q4_ATTN_KVH || p.write_kv == 0u) return;
  ulong kbase = (ulong)row * (Q4_ATTN_KVH * Q4_ATTN_HD) + kvh * Q4_ATTN_HD;
  float kv = k_raw[kbase + t];
  float vv = v_raw[kbase + t];
  float inv = rsqrt(q4_tg_sum(kv * kv, tmp, t, 256u) / float(Q4_ATTN_HD) + p.eps);
  float kn = bf(kv * inv * (1.0f + bf16f(k_norm_w[t])));
  if (t < Q4_ROPE_DIM) sh[t] = kn;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float kr = kn;
  if (t < Q4_ROPE_HALF) {
    float angle = q4_mrope_pos_for_freq(mpos, t) * inv_freq[t];
    float cs = bf(cos(angle)), sn = bf(sin(angle));
    kr = bf(sh[t] * cs - sh[t + Q4_ROPE_HALF] * sn);
  } else if (t < Q4_ROPE_DIM) {
    uint fi = t - Q4_ROPE_HALF;
    float angle = q4_mrope_pos_for_freq(mpos, fi) * inv_freq[fi];
    float cs = bf(cos(angle)), sn = bf(sin(angle));
    kr = bf(sh[t] * cs + sh[fi] * sn);
  }
  uint seq_idx = p.is_batch != 0u ? row : 0u;
  uint pos = uint(positions[row]);
  device const ulong *pt = (device const ulong *)page_tables[seq_idx];
  device bfloat *page = (device bfloat *)pt[pos >> Q4_KV_PAGE_SHIFT];
  uint lo = pos & Q4_KV_PAGE_MASK;
  ulong off = (ulong)(lo * Q4_ATTN_KVH + kvh) * Q4_ATTN_HD + t;
  page[off] = bfloat(kr);
  page[Q4_KV_V_OFF + off] = bfloat(vv);
}

// FP8 E4M3 variant of QSA Q/K/V prep and paged KV store: writes packed per-head
// FP8 E4M3 codes plus FP16 scales into `K` and `V` regions of each KV page.
// Grid: (16 + 2, rows), threadgroup: 256.
kernel void q4_qsa_qk_store_fp8(device const float *qg_raw [[buffer(0)]],
                                device const float *k_raw [[buffer(1)]],
                                device const float *v_raw [[buffer(2)]],
                                device const ushort *q_norm_w [[buffer(3)]],
                                device const ushort *k_norm_w [[buffer(4)]],
                                device const float *inv_freq [[buffer(5)]],
                                device const int4 *mrope_pos [[buffer(6)]],
                                device const int *positions [[buffer(7)]],
                                device const ulong *page_tables [[buffer(8)]],
                                device bfloat *q_out [[buffer(9)]],
                                device bfloat *gate_out [[buffer(10)]],
                                constant Q4QsaStoreParam &p [[buffer(11)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[8];
  threadgroup float2 amax_tmp[8];
  threadgroup float sh[Q4_ROPE_DIM];
  uint kind_h = tg.x, row = tg.y;
  if (row >= p.rows) return;
  int4 mpos = mrope_pos[row];

  if (kind_h < Q4_ATTN_QH) {
    uint h = kind_h;
    ulong src_base = (ulong)row * (Q4_ATTN_QH * Q4_ATTN_HD * 2u) + h * (Q4_ATTN_HD * 2u);
    float qv = qg_raw[src_base + t];
    float gv = qg_raw[src_base + Q4_ATTN_HD + t];
    float inv = rsqrt(q4_tg_sum(qv * qv, tmp, t, 256u) / float(Q4_ATTN_HD) + p.eps);
    float qn = bf(qv * inv * (1.0f + bf16f(q_norm_w[t])));
    if (t < Q4_ROPE_DIM) sh[t] = qn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qr = qn;
    if (t < Q4_ROPE_HALF) {
      float angle = q4_mrope_pos_for_freq(mpos, t) * inv_freq[t];
      float cs = bf(cos(angle)), sn = bf(sin(angle));
      qr = bf(sh[t] * cs - sh[t + Q4_ROPE_HALF] * sn);
    } else if (t < Q4_ROPE_DIM) {
      uint fi = t - Q4_ROPE_HALF;
      float angle = q4_mrope_pos_for_freq(mpos, fi) * inv_freq[fi];
      float cs = bf(cos(angle)), sn = bf(sin(angle));
      qr = bf(sh[t] * cs + sh[fi] * sn);
    }
    ulong dst_idx = (ulong)row * (Q4_ATTN_QH * Q4_ATTN_HD) + h * Q4_ATTN_HD + t;
    q_out[dst_idx] = bfloat(qr);
    gate_out[dst_idx] = bfloat(gv);
    return;
  }

  uint kvh = kind_h - Q4_ATTN_QH;
  if (kvh >= Q4_ATTN_KVH || p.write_kv == 0u) return;
  ulong kbase = (ulong)row * (Q4_ATTN_KVH * Q4_ATTN_HD) + kvh * Q4_ATTN_HD;
  float kv = k_raw[kbase + t];
  float vv = v_raw[kbase + t];
  float inv = rsqrt(q4_tg_sum(kv * kv, tmp, t, 256u) / float(Q4_ATTN_HD) + p.eps);
  float kn = bf(kv * inv * (1.0f + bf16f(k_norm_w[t])));
  if (t < Q4_ROPE_DIM) sh[t] = kn;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float kr = kn;
  if (t < Q4_ROPE_HALF) {
    float angle = q4_mrope_pos_for_freq(mpos, t) * inv_freq[t];
    float cs = bf(cos(angle)), sn = bf(sin(angle));
    kr = bf(sh[t] * cs - sh[t + Q4_ROPE_HALF] * sn);
  } else if (t < Q4_ROPE_DIM) {
    uint fi = t - Q4_ROPE_HALF;
    float angle = q4_mrope_pos_for_freq(mpos, fi) * inv_freq[fi];
    float cs = bf(cos(angle)), sn = bf(sin(angle));
    kr = bf(sh[t] * cs + sh[fi] * sn);
  }

  float2 amax = q4_tg_max2(fabs(kr), fabs(vv), amax_tmp, t, 256u);
  half k_s256 = q4_fp8_head_scale256(amax.x);
  half v_s256 = q4_fp8_head_scale256(amax.y);
  uchar k_code = amax.x > 0.0f ? q4_fp8_encode(kr * (Q4_FP8_KV_SCALE / float(k_s256))) : 0u;
  uchar v_code = amax.y > 0.0f ? q4_fp8_encode(vv * (Q4_FP8_KV_SCALE / float(v_s256))) : 0u;

  uint seq_idx = p.is_batch != 0u ? row : 0u;
  uint pos = uint(positions[row]);
  device const ulong *pt = (device const ulong *)page_tables[seq_idx];
  device uchar *page = (device uchar *)pt[pos >> Q4_KV_PAGE_SHIFT];
  uint lo = pos & Q4_KV_PAGE_MASK;
  ulong off = (ulong)(lo * Q4_ATTN_KVH + kvh) * Q4_ATTN_HD + t;
  page[off] = k_code;
  page[Q4_KV_FP8_V_BYTE_OFF + off] = v_code;
  if (t == 0u) {
    ((device half2 *)(page + Q4_KV_FP8_SCALES_BYTE_OFF))[lo * Q4_ATTN_KVH + kvh] =
        half2(k_s256, v_s256);
  }
}

// Splits `index_qk_proj` `[rows, 640]` into `iq [rows, 4, 128]` (normed +
// rotated) and un-normed `ik [128]`. Accumulates `ik` into each sequence's
// 4-token compression tail (`[4, 128]` BF16 + `int4` group-start M-RoPE pos),
// emitting a compressed key `ik_comp[g, 128]` whenever `pos % 4 == 3`.
// Grid: (4 + 1, is_batch ? rows : 1) for `tg.x == 4`, `(4, rows)` for Q!
// For simplicity: `q4_idx_q_prep` prepares `iq` in parallel across all rows,
// and `q4_idx_k_compress` updates tails and writes complete groups.
kernel void q4_idx_q_prep(device const float *qk_raw [[buffer(0)]],
                          device const ushort *q_norm_w [[buffer(1)]],
                          device const float *inv_freq [[buffer(2)]],
                          device const int4 *mrope_pos [[buffer(3)]],
                          device bfloat *iq_out [[buffer(4)]],
                          constant Q4IdxPrepParam &p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[4];
  threadgroup float sh[Q4_ROPE_DIM];
  uint h = tg.x, row = tg.y;
  if (h >= Q4_IDX_QH || row >= p.rows) return;
  float v = qk_raw[(ulong)row * ((Q4_IDX_QH + 1u) * Q4_IDX_HD) + h * Q4_IDX_HD + t];
  uint sg = t >> 5u, lane = t & 31u;
  float sq = simd_sum(v * v);
  if (lane == 0u) tmp[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((tmp[0] + tmp[1] + tmp[2] + tmp[3]) / float(Q4_IDX_HD) + p.eps);
  float vn = bf(v * inv * (1.0f + bf16f(q_norm_w[t])));
  if (t < Q4_ROPE_DIM) sh[t] = vn;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vr = vn;
  int4 mpos = mrope_pos[row];
  if (t < Q4_ROPE_HALF) {
    float angle = q4_mrope_pos_for_freq(mpos, t) * inv_freq[t];
    float cs = bf(cos(angle)), sn = bf(sin(angle));
    vr = bf(sh[t] * cs - sh[t + Q4_ROPE_HALF] * sn);
  } else if (t < Q4_ROPE_DIM) {
    uint fi = t - Q4_ROPE_HALF;
    float angle = q4_mrope_pos_for_freq(mpos, fi) * inv_freq[fi];
    float cs = bf(cos(angle)), sn = bf(sin(angle));
    vr = bf(sh[t] * cs + sh[fi] * sn);
  }
  iq_out[(ulong)row * (Q4_IDX_QH * Q4_IDX_HD) + h * Q4_IDX_HD + t] = bfloat(vr);
}

// Compresses block-4 indexer keys `mean -> bf -> (1+w) RMSNorm -> group-start M-RoPE`.
// `tail_k_ptrs[s]` holds `[4, 128]` bfloat; `tail_pos_ptrs[s]` holds `int4` (pos of slot 0).
// Grid: (is_batch ? rows : 1, 1), threadgroup: 128.
kernel void q4_idx_k_compress(device const float *qk_raw [[buffer(0)]],
                              device const ushort *k_norm_w [[buffer(1)]],
                              device const float *inv_freq [[buffer(2)]],
                              device const int4 *mrope_pos [[buffer(3)]],
                              device const int *positions [[buffer(4)]],
                              device const ulong *page_tables [[buffer(5)]],
                              device const ulong *tail_k_ptrs [[buffer(6)]],
                              device const ulong *tail_pos_ptrs [[buffer(7)]],
                              constant Q4IdxPrepParam &p [[buffer(8)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[4];
  threadgroup float sh[Q4_ROPE_DIM];
  threadgroup int4 gpos_s;
  uint sg = t >> 5u, lane = t & 31u;

  uint seq_idx = p.is_batch != 0u ? tg : 0u;
  uint r_start = p.is_batch != 0u ? tg : 0u;
  uint r_end = p.is_batch != 0u ? (tg + 1u) : p.rows;
  if (r_start >= p.rows) return;

  device const ulong *pt = (device const ulong *)page_tables[seq_idx];
  device bfloat *tk = (device bfloat *)tail_k_ptrs[seq_idx];
  device int4 *tpos = (device int4 *)tail_pos_ptrs[seq_idx];

  float slot0 = float(tk[0u * Q4_IDX_HD + t]);
  float slot1 = float(tk[1u * Q4_IDX_HD + t]);
  float slot2 = float(tk[2u * Q4_IDX_HD + t]);
  if (t == 0u) gpos_s = tpos[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint row = r_start; row < r_end; row++) {
    uint pos = uint(positions[row]);
    uint slot = pos & 3u;
    float kv = bf(qk_raw[(ulong)row * ((Q4_IDX_QH + 1u) * Q4_IDX_HD) + Q4_IDX_QH * Q4_IDX_HD + t]);
    if (slot == 0u) {
      slot0 = kv;
      if (t == 0u) gpos_s = mrope_pos[row];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (slot == 1u) {
      slot1 = kv;
    } else if (slot == 2u) {
      slot2 = kv;
    } else {
      float mean_k = bf((slot0 + slot1 + slot2 + kv) * 0.25f);
      float sq = simd_sum(mean_k * mean_k);
      if (lane == 0u) tmp[sg] = sq;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float inv = rsqrt((tmp[0] + tmp[1] + tmp[2] + tmp[3]) / float(Q4_IDX_HD) + p.eps);
      float kn = bf(mean_k * inv * (1.0f + bf16f(k_norm_w[t])));
      if (t < Q4_ROPE_DIM) sh[t] = kn;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int4 mpos = gpos_s;
      float kr = kn;
      if (t < Q4_ROPE_HALF) {
        float angle = q4_mrope_pos_for_freq(mpos, t) * inv_freq[t];
        float cs = bf(cos(angle)), sn = bf(sin(angle));
        kr = bf(sh[t] * cs - sh[t + Q4_ROPE_HALF] * sn);
      } else if (t < Q4_ROPE_DIM) {
        uint fi = t - Q4_ROPE_HALF;
        float angle = q4_mrope_pos_for_freq(mpos, fi) * inv_freq[fi];
        float cs = bf(cos(angle)), sn = bf(sin(angle));
        kr = bf(sh[t] * cs + sh[fi] * sn);
      }
      uint g = pos >> 2u;
      device bfloat *page = (device bfloat *)pt[g >> Q4_KV_PAGE_GROUPS_SHIFT];
      uint glo = g & Q4_KV_PAGE_GROUPS_MASK;
      page[p.ik_bf_off + glo * Q4_IDX_HD + t] = bfloat(kr);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (p.write_tail != 0u) {
    tk[0u * Q4_IDX_HD + t] = bfloat(slot0);
    tk[1u * Q4_IDX_HD + t] = bfloat(slot1);
    tk[2u * Q4_IDX_HD + t] = bfloat(slot2);
    if (t == 0u) tpos[0] = gpos_s;
  }
}

// Scores complete compressed key groups for each query row:
// `score[row, g] = sum_{h=0..4} relu(dot(iq[row, h], ik_comp[g])) / sqrt(128)`.
// Each simdgroup scores 1 group (32 lanes x 4 dims = 128 dims!).
// Grid: (ceil(max_groups / 8), rows), threadgroup: 256 (8 simdgroups).
kernel void q4_idx_score(device const bfloat *iq [[buffer(0)]],
                         device const int *positions [[buffer(1)]],
                         device const ulong *page_tables [[buffer(2)]],
                         device float *scores [[buffer(3)]],
                         constant Q4IdxScoreParam &p [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint row = tg.y;
  if (row >= p.rows) return;
  uint n_groups = (uint(positions[row]) + 1u) >> 2u;
  uint g = tg.x * 8u + sg;
  if (g >= p.max_groups) return;
  if (g >= n_groups) {
    if (lane == 0u) scores[(ulong)row * p.max_groups + g] = -INFINITY;
    return;
  }
  uint seq_idx = p.is_batch != 0u ? row : 0u;
  device const ulong *pt = (device const ulong *)page_tables[seq_idx];
  device const bfloat *page = (device const bfloat *)pt[g >> Q4_KV_PAGE_GROUPS_SHIFT];
  uint glo = g & Q4_KV_PAGE_GROUPS_MASK;
  float4 kv = float4(((device const bfloat4 *)(page + p.ik_bf_off + glo * Q4_IDX_HD))[lane]);
  device const bfloat4 *qb = (device const bfloat4 *)(iq + (ulong)row * (Q4_IDX_QH * Q4_IDX_HD));
  float s0 = simd_sum(dot(float4(qb[0u * 32u + lane]), kv));
  float s1 = simd_sum(dot(float4(qb[1u * 32u + lane]), kv));
  float s2 = simd_sum(dot(float4(qb[2u * 32u + lane]), kv));
  float s3 = simd_sum(dot(float4(qb[3u * 32u + lane]), kv));
  if (lane == 0u) {
    float total = (max(s0, 0.0f) + max(s1, 0.0f) + max(s2, 0.0f) + max(s3, 0.0f)) *
                  rsqrt(float(Q4_IDX_HD));
    scores[(ulong)row * p.max_groups + g] = total;
  }
}

// Exact deterministic 4-pass MSB 8-bit radix top-512 group selection for
// non-negative scores. Ties break by smallest group index `g`.
// When `n_groups <= 512`, writes `0..n_groups` and `-1` padding.
// Grid: (rows, 1), threadgroup: 256.
kernel void q4_idx_topk_512(device const float *scores [[buffer(0)]],
                            device const int *positions [[buffer(1)]],
                            device int *sel_out [[buffer(2)]],
                            constant Q4IdxTopkParam &p [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[Q4_RADIX_BINS];
  threadgroup uint shared_pref;
  threadgroup uint shared_need;
  threadgroup uint sg_gt[8];
  threadgroup uint sg_eq[8];
  threadgroup uint base_gt;
  threadgroup uint base_eq;

  if (row >= p.rows) return;
  uint n_groups = (uint(positions[row]) + 1u) >> 2u;
  device int *dst = sel_out + (ulong)row * Q4_IDX_BUDGET_GROUPS;
  if (n_groups <= Q4_IDX_BUDGET_GROUPS) {
    for (uint i = t; i < Q4_IDX_BUDGET_GROUPS; i += 256u) {
      dst[i] = i < n_groups ? int(i) : -1;
    }
    return;
  }

  device const float *sr = scores + (ulong)row * p.score_stride;
  uint prefix = 0u;
  uint mask = 0u;
  uint need = Q4_IDX_BUDGET_GROUPS;

  for (int pass = 0; pass < 4; pass++) {
    uint shift = uint((3 - pass) * 8);
    atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = t; g < n_groups; g += 256u) {
      float v = sr[g];
      uint key = v > 0.0f ? as_type<uint>(v) : 0u;
      if ((key & mask) == prefix) {
        uint bin = (key >> shift) & 0xffu;
        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t == 0u) {
      uint run = 0u;
      uint chosen = 0u;
      for (int b = 255; b >= 0; b--) {
        uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
        if (run + c >= need) {
          chosen = uint(b);
          break;
        }
        run += c;
      }
      shared_pref = prefix | (chosen << shift);
      shared_need = need - run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = shared_pref;
    need = shared_need;
    mask |= (0xffu << shift);
  }

  uint thresh = prefix;
  uint ties_budget = need;
  uint sg = t >> 5u, lane = t & 31u;
  if (t == 0u) {
    base_gt = 0u;
    base_eq = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint n_tiles = (n_groups + 255u) >> 8u;
  uint gt_total_expected = Q4_IDX_BUDGET_GROUPS - ties_budget;
  for (uint ti = 0u; ti < n_tiles; ti++) {
    uint g = ti * 256u + t;
    uint is_gt = 0u, is_eq = 0u;
    if (g < n_groups) {
      float v = sr[g];
      uint key = v > 0.0f ? as_type<uint>(v) : 0u;
      is_gt = key > thresh ? 1u : 0u;
      is_eq = key == thresh ? 1u : 0u;
    }
    uint p_gt = simd_prefix_exclusive_sum(is_gt);
    uint p_eq = simd_prefix_exclusive_sum(is_eq);
    if (lane == 31u) {
      sg_gt[sg] = p_gt + is_gt;
      sg_eq[sg] = p_eq + is_eq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off_gt = 0u, off_eq = 0u;
    for (uint s = 0u; s < sg; s++) {
      off_gt += sg_gt[s];
      off_eq += sg_eq[s];
    }
    if (is_gt != 0u) {
      uint slot = base_gt + off_gt + p_gt;
      if (slot < gt_total_expected) dst[slot] = int(g);
    } else if (is_eq != 0u) {
      uint eq_idx = base_eq + off_eq + p_eq;
      if (eq_idx < ties_budget) dst[gt_total_expected + eq_idx] = int(g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      uint t_gt = 0u, t_eq = 0u;
      for (uint s = 0u; s < 8u; s++) {
        t_gt += sg_gt[s];
        t_eq += sg_eq[s];
      }
      base_gt += t_gt;
      base_eq += t_eq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Split-K GQA FlashAttention (stage 1) sharing each KV head read across all 8
// Q heads (8 simdgroups = 256 threads; lane loads 8 consecutive dims = 2 bfloat4).
// Handles both dense causal (`n_groups <= 512`) and sparse (`sel_groups + tail`).
// Outputs:
//   part_o: `[rows, nparts, 16, 256]` float
//   part_ml: `[rows, nparts, 16]` float2 (`(max_log2, sum)`)
// Grid: (nparts * 2, rows), threadgroup: 256 (8 simdgroups = 8 Q heads per KV head!).
kernel void q4_qsa_attend_part(device const bfloat *q [[buffer(0)]],
                               device const int *positions [[buffer(1)]],
                               device const ulong *page_tables [[buffer(2)]],
                               device const int *sel_groups [[buffer(3)]],
                               device float *part_o [[buffer(4)]],
                               device float2 *part_ml [[buffer(5)]],
                               constant Q4AttendDecodeParam &p [[buffer(6)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat4 k_sh4[Q4_ATTN_HD / 4u];
  threadgroup bfloat4 v_sh4[Q4_ATTN_HD / 4u];
  threadgroup bfloat *k_sh = (threadgroup bfloat *)k_sh4;
  threadgroup bfloat *v_sh = (threadgroup bfloat *)v_sh4;

  uint row = tg.y;
  if (row >= p.rows) return;
  uint kvh = tg.x / p.nparts;
  uint part = tg.x % p.nparts;
  uint qh = kvh * Q4_ATTN_GQA + sg;
  uint t = sg * 32u + lane;

  uint pos = uint(positions[row]);
  uint total_kv = pos + 1u;
  uint n_groups = total_kv >> 2u;
  uint tail_count = total_kv & 3u;
  bool sparse = (p.has_sel != 0u) && (n_groups > Q4_IDX_BUDGET_GROUPS);
  uint n_items = sparse ? (Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP + tail_count) : total_kv;

  uint chunk = (n_items + p.nparts - 1u) / p.nparts;
  uint i_start = part * chunk;
  uint i_end = min(i_start + chunk, n_items);

  ulong q_base = (ulong)row * (Q4_ATTN_QH * Q4_ATTN_HD) + qh * Q4_ATTN_HD;
  const float scale_log2 = rsqrt(float(Q4_ATTN_HD)) * M_LOG2E_F;
  float4 q0 = float4(((device const bfloat4 *)(q + q_base))[lane * 2u]) * scale_log2;
  float4 q1 = float4(((device const bfloat4 *)(q + q_base))[lane * 2u + 1u]) * scale_log2;

  float4 o0 = float4(0.0f);
  float4 o1 = float4(0.0f);
  float rmax = -INFINITY;
  float rsum = 0.0f;

  uint seq_idx = p.is_batch != 0u ? row : 0u;
  device const ulong *pt = (device const ulong *)page_tables[seq_idx];
  device const int *sel = sparse ? (sel_groups + (ulong)row * Q4_IDX_BUDGET_GROUPS) : nullptr;

  for (uint it = i_start; it < i_end; it++) {
    int kv_pos;
    if (!sparse) {
      kv_pos = int(it);
    } else if (it < Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP) {
      int grp = sel[it >> 2u];
      kv_pos = grp >= 0 ? (grp * int(Q4_IDX_GROUP) + int(it & 3u)) : -1;
    } else {
      kv_pos = int(n_groups * Q4_IDX_GROUP + (it - Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP));
    }
    if (kv_pos < 0) continue;

    uint up = uint(kv_pos);
    device const bfloat *page = (device const bfloat *)pt[up >> Q4_KV_PAGE_SHIFT];
    uint lo = up & Q4_KV_PAGE_MASK;
    ulong off = (ulong)(lo * Q4_ATTN_KVH + kvh) * Q4_ATTN_HD + t;
    k_sh[t] = page[off];
    v_sh[t] = page[Q4_KV_V_OFF + off];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 k0 = float4(((threadgroup const bfloat4 *)k_sh)[lane * 2u]);
    float4 k1 = float4(((threadgroup const bfloat4 *)k_sh)[lane * 2u + 1u]);
    float score = simd_sum(dot(q0, k0) + dot(q1, k1));

    float new_max = max(rmax, score);
    float alpha = (rmax == -INFINITY) ? 0.0f : exp2(rmax - new_max);
    float w = exp2(score - new_max);
    rsum = rsum * alpha + w;
    rmax = new_max;

    float4 v0 = float4(((threadgroup const bfloat4 *)v_sh)[lane * 2u]);
    float4 v1 = float4(((threadgroup const bfloat4 *)v_sh)[lane * 2u + 1u]);
    o0 = o0 * alpha + v0 * w;
    o1 = o1 * alpha + v1 * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  ulong o_base = (((ulong)row * p.nparts + part) * Q4_ATTN_QH + qh) * Q4_ATTN_HD;
  ((device float4 *)(part_o + o_base))[lane * 2u] = o0;
  ((device float4 *)(part_o + o_base))[lane * 2u + 1u] = o1;
  if (lane == 0u) {
    part_ml[((ulong)row * p.nparts + part) * Q4_ATTN_QH + qh] = float2(rmax, rsum);
  }
}

// FP8 E4M3 KV split-K GQA FlashAttention (stage 1) sharing dequantized KV
// across all 8 Q heads per KV head in threadgroup memory.
// Grid: (nparts * 2, rows), threadgroup: 256.
kernel void q4_qsa_attend_part_fp8(device const bfloat *q [[buffer(0)]],
                                   device const int *positions [[buffer(1)]],
                                   device const ulong *page_tables [[buffer(2)]],
                                   device const int *sel_groups [[buffer(3)]],
                                   device float *part_o [[buffer(4)]],
                                   device float2 *part_ml [[buffer(5)]],
                                   constant Q4AttendDecodeParam &p [[buffer(6)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 k_sh4[Q4_ATTN_HD / 4u];
  threadgroup half4 v_sh4[Q4_ATTN_HD / 4u];
  threadgroup float2 kv_sc_sh;

  uint row = tg.y;
  if (row >= p.rows) return;
  uint kvh = tg.x / p.nparts;
  uint part = tg.x % p.nparts;
  uint qh = kvh * Q4_ATTN_GQA + sg;
  uint t = sg * 32u + lane;

  uint pos = uint(positions[row]);
  uint total_kv = pos + 1u;
  uint n_groups = total_kv >> 2u;
  uint tail_count = total_kv & 3u;
  bool sparse = (p.has_sel != 0u) && (n_groups > Q4_IDX_BUDGET_GROUPS);
  uint n_items = sparse ? (Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP + tail_count) : total_kv;

  uint chunk = (n_items + p.nparts - 1u) / p.nparts;
  uint i_start = part * chunk;
  uint i_end = min(i_start + chunk, n_items);

  ulong q_base = (ulong)row * (Q4_ATTN_QH * Q4_ATTN_HD) + qh * Q4_ATTN_HD;
  const float scale_log2 = rsqrt(float(Q4_ATTN_HD)) * M_LOG2E_F;
  float4 q0 = float4(((device const bfloat4 *)(q + q_base))[lane * 2u]) * scale_log2;
  float4 q1 = float4(((device const bfloat4 *)(q + q_base))[lane * 2u + 1u]) * scale_log2;

  float4 o0 = float4(0.0f);
  float4 o1 = float4(0.0f);
  float rmax = -INFINITY;
  float rsum = 0.0f;

  uint seq_idx = p.is_batch != 0u ? row : 0u;
  device const ulong *pt = (device const ulong *)page_tables[seq_idx];
  device const int *sel = sparse ? (sel_groups + (ulong)row * Q4_IDX_BUDGET_GROUPS) : nullptr;

  for (uint it = i_start; it < i_end; it++) {
    int kv_pos;
    if (!sparse) {
      kv_pos = int(it);
    } else if (it < Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP) {
      int grp = sel[it >> 2u];
      kv_pos = grp >= 0 ? (grp * int(Q4_IDX_GROUP) + int(it & 3u)) : -1;
    } else {
      kv_pos = int(n_groups * Q4_IDX_GROUP + (it - Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP));
    }
    if (kv_pos < 0) continue;

    uint up = uint(kv_pos);
    device const uchar *page = (device const uchar *)pt[up >> Q4_KV_PAGE_SHIFT];
    uint lo = up & Q4_KV_PAGE_MASK;
    ulong head_off = (ulong)(lo * Q4_ATTN_KVH + kvh) * Q4_ATTN_HD;
    if (t < Q4_KV_FP8_LOAD_WORDS) {
      k_sh4[t] = q4_fp8x4_raw_h(((device const uint *)(page + head_off))[t]);
    } else if (t < Q4_KV_FP8_LOAD_WORDS * 2u) {
      uint idx = t - Q4_KV_FP8_LOAD_WORDS;
      v_sh4[idx] =
          q4_fp8x4_raw_h(((device const uint *)(page + Q4_KV_FP8_V_BYTE_OFF + head_off))[idx]);
    } else if (t == Q4_KV_FP8_LOAD_WORDS * 2u) {
      kv_sc_sh = float2(
          ((device const half2 *)(page + Q4_KV_FP8_SCALES_BYTE_OFF))[lo * Q4_ATTN_KVH + kvh]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 sc = kv_sc_sh;
    float4 k0 = float4(k_sh4[lane * 2u]);
    float4 k1 = float4(k_sh4[lane * 2u + 1u]);
    float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * sc.x;

    float new_max = max(rmax, score);
    float alpha = (rmax == -INFINITY) ? 0.0f : exp2(rmax - new_max);
    float w = exp2(score - new_max);
    rsum = rsum * alpha + w;
    rmax = new_max;

    float wv = w * sc.y;
    float4 v0 = float4(v_sh4[lane * 2u]);
    float4 v1 = float4(v_sh4[lane * 2u + 1u]);
    o0 = o0 * alpha + v0 * wv;
    o1 = o1 * alpha + v1 * wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  ulong o_base = (((ulong)row * p.nparts + part) * Q4_ATTN_QH + qh) * Q4_ATTN_HD;
  ((device float4 *)(part_o + o_base))[lane * 2u] = o0;
  ((device float4 *)(part_o + o_base))[lane * 2u + 1u] = o1;
  if (lane == 0u) {
    part_ml[((ulong)row * p.nparts + part) * Q4_ATTN_QH + qh] = float2(rmax, rsum);
  }
}

// Split-K GQA FlashAttention (stage 2) + fused output gate `* sigmoid(gate)`.
// Grid: (16, rows), threadgroup: 256.
kernel void q4_qsa_attend_combine(device const float *part_o [[buffer(0)]],
                                  device const float2 *part_ml [[buffer(1)]],
                                  device const bfloat *gate [[buffer(2)]],
                                  device float *out [[buffer(3)]],
                                  constant Q4AttendDecodeParam &p [[buffer(4)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]]) {
  uint qh = tg.x, row = tg.y;
  if (qh >= Q4_ATTN_QH || row >= p.rows) return;

  float gmax = -INFINITY;
  for (uint pt = 0u; pt < p.nparts; pt++) {
    float2 ml = part_ml[((ulong)row * p.nparts + pt) * Q4_ATTN_QH + qh];
    if (ml.y > 0.0f) gmax = max(gmax, ml.x);
  }
  float gsum = 0.0f;
  float acc = 0.0f;
  for (uint pt = 0u; pt < p.nparts; pt++) {
    float2 ml = part_ml[((ulong)row * p.nparts + pt) * Q4_ATTN_QH + qh];
    if (ml.y > 0.0f) {
      float scale = exp2(ml.x - gmax);
      gsum += ml.y * scale;
      ulong o_idx = (((ulong)row * p.nparts + pt) * Q4_ATTN_QH + qh) * Q4_ATTN_HD + t;
      acc += part_o[o_idx] * scale;
    }
  }
  ulong dst_idx = (ulong)row * (Q4_ATTN_QH * Q4_ATTN_HD) + qh * Q4_ATTN_HD + t;
  float o_val = gsum > 0.0f ? bf(acc / gsum) : 0.0f;
  float g_val = float(gate[dst_idx]);
  out[dst_idx] = bf(o_val * sigm(g_val));
}

// Prefill single-pass GQA FlashAttention sharing KV across all 8 Q heads with
// fused `* sigmoid(gate)`. Handles dense causal or sparse (`sel_groups + tail`).
// Grid: (2, rows), threadgroup: 256 (8 simdgroups = 8 Q heads per KV head).
kernel void q4_qsa_attend_prefill(device const bfloat *q [[buffer(0)]],
                                  device const bfloat *gate [[buffer(1)]],
                                  device const ulong *page_table [[buffer(2)]],
                                  device const int *sel_groups [[buffer(3)]],
                                  device float *out [[buffer(4)]],
                                  constant Q4AttendPrefillParam &p [[buffer(5)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat4 k_sh4[Q4_ATTN_HD / 4u];
  threadgroup bfloat4 v_sh4[Q4_ATTN_HD / 4u];
  threadgroup bfloat *k_sh = (threadgroup bfloat *)k_sh4;
  threadgroup bfloat *v_sh = (threadgroup bfloat *)v_sh4;

  uint kvh = tg.x, row = tg.y;
  if (kvh >= Q4_ATTN_KVH || row >= p.rows) return;
  uint qh = kvh * Q4_ATTN_GQA + sg;
  uint t = sg * 32u + lane;

  uint pos = p.start_pos + row;
  uint total_kv = pos + 1u;
  uint n_groups = total_kv >> 2u;
  uint tail_count = total_kv & 3u;
  bool sparse = (p.use_sparse != 0u) && (n_groups > Q4_IDX_BUDGET_GROUPS);
  uint n_items = sparse ? (Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP + tail_count) : total_kv;

  ulong q_base = (ulong)row * (Q4_ATTN_QH * Q4_ATTN_HD) + qh * Q4_ATTN_HD;
  const float scale_log2 = rsqrt(float(Q4_ATTN_HD)) * M_LOG2E_F;
  float4 q0 = float4(((device const bfloat4 *)(q + q_base))[lane * 2u]) * scale_log2;
  float4 q1 = float4(((device const bfloat4 *)(q + q_base))[lane * 2u + 1u]) * scale_log2;

  float4 o0 = float4(0.0f);
  float4 o1 = float4(0.0f);
  float rmax = -INFINITY;
  float rsum = 0.0f;
  device const int *sel = sparse ? (sel_groups + (ulong)row * Q4_IDX_BUDGET_GROUPS) : nullptr;

  for (uint it = 0u; it < n_items; it++) {
    int kv_pos;
    if (!sparse) {
      kv_pos = int(it);
    } else if (it < Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP) {
      int grp = sel[it >> 2u];
      kv_pos = grp >= 0 ? (grp * int(Q4_IDX_GROUP) + int(it & 3u)) : -1;
    } else {
      kv_pos = int(n_groups * Q4_IDX_GROUP + (it - Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP));
    }
    if (kv_pos < 0) continue;

    uint up = uint(kv_pos);
    device const bfloat *page = (device const bfloat *)page_table[up >> Q4_KV_PAGE_SHIFT];
    uint lo = up & Q4_KV_PAGE_MASK;
    ulong off = (ulong)(lo * Q4_ATTN_KVH + kvh) * Q4_ATTN_HD + t;
    k_sh[t] = page[off];
    v_sh[t] = page[Q4_KV_V_OFF + off];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 k0 = float4(((threadgroup const bfloat4 *)k_sh)[lane * 2u]);
    float4 k1 = float4(((threadgroup const bfloat4 *)k_sh)[lane * 2u + 1u]);
    float score = simd_sum(dot(q0, k0) + dot(q1, k1));

    float new_max = max(rmax, score);
    float alpha = (rmax == -INFINITY) ? 0.0f : exp2(rmax - new_max);
    float w = exp2(score - new_max);
    rsum = rsum * alpha + w;
    rmax = new_max;

    float4 v0 = float4(((threadgroup const bfloat4 *)v_sh)[lane * 2u]);
    float4 v1 = float4(((threadgroup const bfloat4 *)v_sh)[lane * 2u + 1u]);
    o0 = o0 * alpha + v0 * w;
    o1 = o1 * alpha + v1 * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float inv = rsum > 0.0f ? (1.0f / rsum) : 0.0f;
  float4 g0 = float4(((device const bfloat4 *)(gate + q_base))[lane * 2u]);
  float4 g1 = float4(((device const bfloat4 *)(gate + q_base))[lane * 2u + 1u]);
  float4 r0 = float4(bf(bf(o0.x * inv) * sigm(g0.x)), bf(bf(o0.y * inv) * sigm(g0.y)),
                     bf(bf(o0.z * inv) * sigm(g0.z)), bf(bf(o0.w * inv) * sigm(g0.w)));
  float4 r1 = float4(bf(bf(o1.x * inv) * sigm(g1.x)), bf(bf(o1.y * inv) * sigm(g1.y)),
                     bf(bf(o1.z * inv) * sigm(g1.z)), bf(bf(o1.w * inv) * sigm(g1.w)));
  ((device float4 *)(out + q_base))[lane * 2u] = r0;
  ((device float4 *)(out + q_base))[lane * 2u + 1u] = r1;
}

// FP8 E4M3 KV prefill single-pass GQA FlashAttention with fused output gate
// `* sigmoid(gate)`. Handles dense causal or sparse (`sel_groups + tail`).
// Grid: (2, rows), threadgroup: 256.
kernel void q4_qsa_attend_prefill_fp8(device const bfloat *q [[buffer(0)]],
                                      device const bfloat *gate [[buffer(1)]],
                                      device const ulong *page_table [[buffer(2)]],
                                      device const int *sel_groups [[buffer(3)]],
                                      device float *out [[buffer(4)]],
                                      constant Q4AttendPrefillParam &p [[buffer(5)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 k_sh4[Q4_ATTN_HD / 4u];
  threadgroup half4 v_sh4[Q4_ATTN_HD / 4u];
  threadgroup float2 kv_sc_sh;

  uint kvh = tg.x, row = tg.y;
  if (kvh >= Q4_ATTN_KVH || row >= p.rows) return;
  uint qh = kvh * Q4_ATTN_GQA + sg;
  uint t = sg * 32u + lane;

  uint pos = p.start_pos + row;
  uint total_kv = pos + 1u;
  uint n_groups = total_kv >> 2u;
  uint tail_count = total_kv & 3u;
  bool sparse = (p.use_sparse != 0u) && (n_groups > Q4_IDX_BUDGET_GROUPS);
  uint n_items = sparse ? (Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP + tail_count) : total_kv;

  ulong q_base = (ulong)row * (Q4_ATTN_QH * Q4_ATTN_HD) + qh * Q4_ATTN_HD;
  const float scale_log2 = rsqrt(float(Q4_ATTN_HD)) * M_LOG2E_F;
  float4 q0 = float4(((device const bfloat4 *)(q + q_base))[lane * 2u]) * scale_log2;
  float4 q1 = float4(((device const bfloat4 *)(q + q_base))[lane * 2u + 1u]) * scale_log2;

  float4 o0 = float4(0.0f);
  float4 o1 = float4(0.0f);
  float rmax = -INFINITY;
  float rsum = 0.0f;
  device const int *sel = sparse ? (sel_groups + (ulong)row * Q4_IDX_BUDGET_GROUPS) : nullptr;

  for (uint it = 0u; it < n_items; it++) {
    int kv_pos;
    if (!sparse) {
      kv_pos = int(it);
    } else if (it < Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP) {
      int grp = sel[it >> 2u];
      kv_pos = grp >= 0 ? (grp * int(Q4_IDX_GROUP) + int(it & 3u)) : -1;
    } else {
      kv_pos = int(n_groups * Q4_IDX_GROUP + (it - Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP));
    }
    if (kv_pos < 0) continue;

    uint up = uint(kv_pos);
    device const uchar *page = (device const uchar *)page_table[up >> Q4_KV_PAGE_SHIFT];
    uint lo = up & Q4_KV_PAGE_MASK;
    ulong head_off = (ulong)(lo * Q4_ATTN_KVH + kvh) * Q4_ATTN_HD;
    if (t < Q4_KV_FP8_LOAD_WORDS) {
      k_sh4[t] = q4_fp8x4_raw_h(((device const uint *)(page + head_off))[t]);
    } else if (t < Q4_KV_FP8_LOAD_WORDS * 2u) {
      uint idx = t - Q4_KV_FP8_LOAD_WORDS;
      v_sh4[idx] =
          q4_fp8x4_raw_h(((device const uint *)(page + Q4_KV_FP8_V_BYTE_OFF + head_off))[idx]);
    } else if (t == Q4_KV_FP8_LOAD_WORDS * 2u) {
      kv_sc_sh = float2(
          ((device const half2 *)(page + Q4_KV_FP8_SCALES_BYTE_OFF))[lo * Q4_ATTN_KVH + kvh]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 sc = kv_sc_sh;
    float4 k0 = float4(k_sh4[lane * 2u]);
    float4 k1 = float4(k_sh4[lane * 2u + 1u]);
    float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * sc.x;

    float new_max = max(rmax, score);
    float alpha = (rmax == -INFINITY) ? 0.0f : exp2(rmax - new_max);
    float w = exp2(score - new_max);
    rsum = rsum * alpha + w;
    rmax = new_max;

    float wv = w * sc.y;
    float4 v0 = float4(v_sh4[lane * 2u]);
    float4 v1 = float4(v_sh4[lane * 2u + 1u]);
    o0 = o0 * alpha + v0 * wv;
    o1 = o1 * alpha + v1 * wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float inv = rsum > 0.0f ? (1.0f / rsum) : 0.0f;
  float4 g0 = float4(((device const bfloat4 *)(gate + q_base))[lane * 2u]);
  float4 g1 = float4(((device const bfloat4 *)(gate + q_base))[lane * 2u + 1u]);
  float4 r0 = float4(bf(bf(o0.x * inv) * sigm(g0.x)), bf(bf(o0.y * inv) * sigm(g0.y)),
                     bf(bf(o0.z * inv) * sigm(g0.z)), bf(bf(o0.w * inv) * sigm(g0.w)));
  float4 r1 = float4(bf(bf(o1.x * inv) * sigm(g1.x)), bf(bf(o1.y * inv) * sigm(g1.y)),
                     bf(bf(o1.z * inv) * sigm(g1.z)), bf(bf(o1.w * inv) * sigm(g1.w)));
  ((device float4 *)(out + q_base))[lane * 2u] = r0;
  ((device float4 *)(out + q_base))[lane * 2u + 1u] = r1;
}

// ---- FP8 [128, 128] block-scaled MoE + shared expert ----

// Softmax top-8 router with `norm_topk_prob = true` and BF16-rounded weights.
// Grid: (rows, 1), threadgroup: 256 (1 thread per expert!).
kernel void q4_route_topk(device const float *logits [[buffer(0)]],
                          device uint *route_ids [[buffer(1)]],
                          device float *route_wts [[buffer(2)]],
                          constant Q4RouteParam &p [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]]) {
  threadgroup float max_tmp[8];
  threadgroup float sum_tmp[8];
  threadgroup float vals[8u * Q4_TOPK];
  threadgroup uint idxs[8u * Q4_TOPK];
  threadgroup float sel[Q4_TOPK];
  if (row >= p.rows) return;

  float lg = logits[(ulong)row * Q4_EXPERTS + t];
  float smax = simd_max(lg);
  uint lane = t & 31u, sg = t >> 5u;
  if (lane == 0u) max_tmp[sg] = smax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = max_tmp[0];
  for (uint s = 1u; s < 8u; s++) gmax = max(gmax, max_tmp[s]);
  float ex = exp(lg - gmax);
  float denom = q4_tg_sum(ex, sum_tmp, t, 256u);
  float prob = ex / denom;

  device uint *out_ids = route_ids + (ulong)row * Q4_TOPK;
  group_topk(prob, t, Q4_TOPK, vals, idxs, out_ids, sel, t, 256u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t < Q4_TOPK) {
    float top_sum = 0.0f;
    for (uint k = 0u; k < Q4_TOPK; k++) top_sum += sel[k];
    route_wts[(ulong)row * Q4_TOPK + t] = bf(sel[t] / top_sum);
  }
}

// Shared expert scalar gate dot product: `out[row] = bf(dot(x[row], w))`.
// Grid: (rows, 1), threadgroup: 256.
kernel void q4_shared_gate_dot(device const ushort *w [[buffer(0)]],
                               device const float *x [[buffer(1)]],
                               device float *out [[buffer(2)]],
                               constant Q4RouteParam &p [[buffer(3)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[8];
  if (row >= p.rows) return;
  device const float4 *xr = (device const float4 *)(x + (ulong)row * Q4_HIDDEN);
  device const uint2 *wr = (device const uint2 *)w;
  float acc = 0.0f;
  for (uint c = t; c < Q4_HIDDEN / 4u; c += 256u) {
    float4 prod = bf16x4(wr[c]) * xr[c];
    acc += prod.x + prod.y + prod.z + prod.w;
  }
  float total = q4_tg_sum(acc, tmp, t, 256u);
  if (t == 0u) out[row] = bf(total);
}

// Shared expert SwiGLU: `out[i] = bf(bf(silu(g[i])) * u[i])`.
// Grid: ceil(count / 256), threadgroup: 256.
kernel void q4_swiglu_bf(device const float *g [[buffer(0)]],
                         device const float *u [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant uint &count [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  out[i] = bf(bf(q4_silu(g[i])) * u[i]);
}

// Quantize each routed activation once. Four lanes share 16 values. The
// E2M1 value times its E4M3 block scale is exactly representable in BF16.
// Keep the tensor scales for the FP32 accumulator's final multiplication.
constant constexpr uint Q4_NV_GROUP = 16u;
constant constexpr float Q4_NV_LIMIT = 6.0f;
constant constexpr float Q4_MIN_E4M3 = 1.0f / Q4_FP8_SUBNORMAL_INV;

template <typename V>
kernel void q4_quantize_nvfp4(device V *values [[buffer(0)]],
                              constant float &scale [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
  float4 v = float4(values[i]);
  float4 a = fabs(v);
  float peak = max(max(a.x, a.y), max(a.z, a.w));
  peak = max(peak, simd_shuffle_xor(peak, 1u));
  peak = max(peak, simd_shuffle_xor(peak, 2u));
  float normalized = clamp(peak / (Q4_NV_LIMIT * scale), Q4_MIN_E4M3, Q4_FP8_MAX_VAL);
  float block = fp8(q4_fp8_encode(normalized));
  float4 z = a * (1.0f / (block * scale));
  // E2M1 spacing doubles at 2 and 4. rint breaks halfway ties to even.
  float4 step = select(select(float4(0.5f), float4(1.0f), z >= 2.0f), float4(2.0f), z >= 4.0f);
  float4 q = min(rint(z / step) * step, float4(Q4_NV_LIMIT));
  values[i] = V(copysign(q * block, v));
}
template [[host_name("q4_nvfp4_quant_gate_up")]] kernel void q4_quantize_nvfp4<float4>(device float4 *, constant float &, uint);
template [[host_name("q4_nvfp4_quant_down")]] kernel void q4_quantize_nvfp4<bfloat4>(device bfloat4 *, constant float &, uint);

// Specialize the indirect projections so FP8 keeps its original reduction order.
enum Q4Projection { Q4Fp8, Q4Nvfp4, Q4Bf16 };

// One simdgroup accumulates four output rows, one group of 16 inputs per lane.
// Both NVFP4 and unquantized BF16 loads require only eight-byte alignment.
template <Q4Projection F, uint K, typename V>
inline float4 q4_expert_dot4(device const uchar *weight, device const float *scales,
                             device const V *x, uint n0, uint lane) {
  constexpr uint groups = K / Q4_NV_GROUP;
  float4 acc = 0.0f;
  for (uint g = lane; g < groups; g += Q4_SIMD) {
    float4 x0 = float4(x[g * 4]), x1 = float4(x[g * 4 + 1]);
    float4 x2 = float4(x[g * 4 + 2]), x3 = float4(x[g * 4 + 3]);
#pragma unroll
    for (uint r = 0; r < 4; ++r) {
      uint index = (n0 + r) * groups + g;
      float4 a, b, c, d;
      float s = 1.0f;
      if (F == Q4Nvfp4) {
        uint2 packed = ((device const uint2 *)weight)[index];
        fp4x8(packed.x, a, b);
        fp4x8(packed.y, c, d);
        s = fp8(((device const uchar *)scales)[index]);
      } else {
        device const bfloat4 *w = (device const bfloat4 *)weight + index * 4;
        a = float4(w[0]); b = float4(w[1]);
        c = float4(w[2]); d = float4(w[3]);
      }
      float4 v = (a * x0 + b * x1) + (c * x2 + d * x3);
      acc[r] += ((v.x + v.y) + (v.z + v.w)) * s;
    }
  }
  return float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
}

// Decode / small-batch indirect fused `gate_proj + up_proj + SwiGLU`.
// 16 consecutive lanes cover exactly one 128-byte FP8 K-block (`16 * uint2`).
// Grid: (512 / 32 = 16, rows * 8), threadgroup: 256 (8 simdgroups, 4 rows each).
template <Q4Projection F>
kernel void q4_moe_up_swiglu_mv(device const Q4ExpertAddr *experts [[buffer(0)]],
                                    device const float *x [[buffer(1)]],
                                    device const uint *route_ids [[buffer(2)]],
                                    device bfloat *inter [[buffer(3)]],
                                    constant Q4MoeMvParam &p [[buffer(4)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  uint pair = tg.y;
  uint row_tok = pair / Q4_TOPK;
  if (row_tok >= p.rows) return;
  uint n0 = (tg.x * 8u + sg) * 4u;
  if (n0 >= Q4_MOE_INTER) return;

  uint e = route_ids[pair];
  Q4ExpertAddr ea = experts[e];
  float4 ag, au;
  if (F == Q4Fp8) {
    uint nb = n0 >> 7u;  // 0..3; all 4 rows share one 128-row scale block.
    uint kb_half = lane >> 4u;
    uint in_blk = lane & 15u;
    constexpr uint k_blocks = Q4_HIDDEN / Q4_FP8_BLK;  // 16
    constexpr uint chunks = Q4_HIDDEN / 8u;            // 256

    device const float4 *xr = (device const float4 *)(x + (ulong)row_tok * Q4_HIDDEN);
    device const uint2 *wg = (device const uint2 *)(ea.w_gate + (ulong)n0 * Q4_HIDDEN);
    device const uint2 *wu = (device const uint2 *)(ea.w_up + (ulong)n0 * Q4_HIDDEN);
    device const float *sg_row = ea.s_gate + nb * k_blocks;
    device const float *su_row = ea.s_up + nb * k_blocks;

    ag = float4(0.0f);
    au = float4(0.0f);
    for (uint step = 0u; step < k_blocks / 2u; step++) {
      uint kb = step * 2u + kb_half;
      uint c = kb * 16u + in_blk;
      float sc_g = sg_row[kb] * Q4_FP8_UNSCALE;
      float sc_u = su_row[kb] * Q4_FP8_UNSCALE;
      float4 x0 = xr[2u * c];
      float4 x1 = xr[2u * c + 1u];
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
        uint2 qg = wg[r * chunks + c];
        float4 pg = fp8x4(qg.x) * x0 + fp8x4(qg.y) * x1;
        ag[r] += (pg.x + pg.y + pg.z + pg.w) * sc_g;
        uint2 qu = wu[r * chunks + c];
        float4 pu = fp8x4(qu.x) * x0 + fp8x4(qu.y) * x1;
        au[r] += (pu.x + pu.y + pu.z + pu.w) * sc_u;
      }
    }
    ag = float4(simd_sum(ag.x), simd_sum(ag.y), simd_sum(ag.z), simd_sum(ag.w));
    au = float4(simd_sum(au.x), simd_sum(au.y), simd_sum(au.z), simd_sum(au.w));
  } else {
    device const float4 *xr = (device const float4 *)(x + (ulong)row_tok * Q4_HIDDEN);
    ag = q4_expert_dot4<F, Q4_HIDDEN>(ea.w_gate, ea.s_gate, xr, n0, lane);
    au = q4_expert_dot4<F, Q4_HIDDEN>(ea.w_up, ea.s_up, xr, n0, lane);
    if (F == Q4Nvfp4) {
      ag *= ea.factor.x;
      au *= ea.factor.y;
    }
  }
  if (lane < 4u) {
    float gv = bf(ag[lane]);
    float uv = bf(au[lane]);
    inter[(ulong)pair * Q4_MOE_INTER + n0 + lane] = bfloat(bf(bf(q4_silu(gv)) * uv));
  }
}

// Decode / small-batch fused indirect `down_proj` across all 8
// routed experts + weighted sum + optional gated shared expert + optional
// 4-stream hyper-connection residual injection into `h` (zero extra DRAM writes).
// Grid: (2048 / 16 = 128, rows), threadgroup: 128 (4 simdgroups, 4 rows each).
template <Q4Projection F>
kernel void q4_moe_down_reduce_mv(device const Q4ExpertAddr *experts [[buffer(0)]],
                                      device const bfloat *inter [[buffer(1)]],
                                      device const uint *route_ids [[buffer(2)]],
                                      device const float *route_wts [[buffer(3)]],
                                      device const float *shared_out [[buffer(4)]],
                                      device const float *shared_gate [[buffer(5)]],
                                      device const float *inj [[buffer(6)]],
                                      device float *h_or_y [[buffer(7)]],
                                      constant Q4MoeMvParam &p [[buffer(8)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  uint row_tok = tg.y;
  if (row_tok >= p.rows) return;
  uint n0 = (tg.x * 4u + sg) * 4u;
  if (n0 >= Q4_HIDDEN) return;

  uint nb = n0 >> 7u;  // 0..15; all 4 rows share one 128-row scale block.
  uint kb_half = lane >> 4u;
  uint in_blk = lane & 15u;
  constexpr uint k_blocks = Q4_MOE_INTER / Q4_FP8_BLK;  // 4
  constexpr uint chunks = Q4_MOE_INTER / 8u;            // 64

  float4 total = float4(0.0f);
  ulong pair_base = (ulong)row_tok * Q4_TOPK;
  for (uint k = 0u; k < Q4_TOPK; k++) {
    uint e = route_ids[pair_base + k];
    float rw = route_wts[pair_base + k];
    Q4ExpertAddr ea = experts[e];
    device const bfloat4 *hr =
        (device const bfloat4 *)(inter + (pair_base + k) * Q4_MOE_INTER);
    float4 acc;
    if (F == Q4Fp8) {
      device const uint2 *wd = (device const uint2 *)(ea.w_down + (ulong)n0 * Q4_MOE_INTER);
      device const float *sd_row = ea.s_down + nb * k_blocks;
      acc = float4(0.0f);
      for (uint step = 0u; step < k_blocks / 2u; step++) {
        uint kb = step * 2u + kb_half;
        uint c = kb * 16u + in_blk;
        float sc = sd_row[kb] * Q4_FP8_UNSCALE;
        float4 x0 = float4(hr[2u * c]);
        float4 x1 = float4(hr[2u * c + 1u]);
#pragma unroll
        for (uint r = 0u; r < 4u; r++) {
          uint2 qd = wd[r * chunks + c];
          float4 pd = fp8x4(qd.x) * x0 + fp8x4(qd.y) * x1;
          acc[r] += (pd.x + pd.y + pd.z + pd.w) * sc;
        }
      }
      acc = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
    } else {
      acc = q4_expert_dot4<F, Q4_MOE_INTER>(ea.w_down, ea.s_down, hr, n0, lane);
      if (F == Q4Nvfp4) acc *= ea.factor.z;
    }
    if (lane < 4u) {
      total[lane] = bf(total[lane] + bf(bf(acc[lane]) * rw));
    }
  }

  if (lane < 4u) {
    uint d = n0 + lane;
    float y = total[lane];
    if (p.has_shared != 0u) {
      float sg_w = bf(sigm(shared_gate[row_tok]));
      float sh_v = shared_out[(ulong)row_tok * Q4_HIDDEN + d];
      y = bf(y + bf(sg_w * sh_v));
    }
    if (p.has_inject != 0u) {
      ulong hbase = (ulong)row_tok * Q4_HC_HIDDEN + d;
      ulong ibase = (ulong)row_tok * Q4_HC;
      for (uint s = 0u; s < Q4_HC; s++) {
        h_or_y[hbase + (ulong)s * Q4_HIDDEN] =
            bf(h_or_y[hbase + (ulong)s * Q4_HIDDEN] + bf(y * inj[ibase + s]));
      }
    } else {
      h_or_y[(ulong)row_tok * Q4_HIDDEN + d] = y;
    }
  }
}

// Prefill grouped FP8 [128, 128] stage helper: dequantizes a `[64, 64]` weight
// tile from `w [n, k]` with `s [n/128, k/128]` into threadgroup BF16 `ws`.
inline void q4_stage_fp8_block_tile(device const uchar *w, device const float *s,
                                    uint n0, uint k0, uint n, uint k,
                                    threadgroup bfloat *ws, uint t) {
  uint k_blocks = k >> 7u;
  uint r_local = t >> 1u;      // 0..63
  uint half_k = (t & 1u) * 32u;  // 0 or 32
  uint r_global = n0 + r_local;
  float sc = s[(r_global >> 7u) * k_blocks + (k0 >> 7u)] * Q4_FP8_UNSCALE;
  threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(ws + r_local * Q4_MOE_MM_TILE + half_k);
  if (r_global < n) {
    // Safetensors expert offsets are guaranteed 8-byte aligned (not always 16-byte).
    device const uint2 *src =
        (device const uint2 *)(w + (ulong)r_global * k + k0 + half_k);
    uint2 a0 = src[0];
    uint2 a1 = src[1];
    uint2 b0 = src[2];
    uint2 b1 = src[3];
    dst[0] = bfloat4(fp8x4(a0.x) * sc);
    dst[1] = bfloat4(fp8x4(a0.y) * sc);
    dst[2] = bfloat4(fp8x4(a1.x) * sc);
    dst[3] = bfloat4(fp8x4(a1.y) * sc);
    dst[4] = bfloat4(fp8x4(b0.x) * sc);
    dst[5] = bfloat4(fp8x4(b0.y) * sc);
    dst[6] = bfloat4(fp8x4(b1.x) * sc);
    dst[7] = bfloat4(fp8x4(b1.y) * sc);
  } else {
    for (uint i = 0u; i < 8u; i++) dst[i] = bfloat4(bfloat(0.0f));
  }
}

// Every Qwen4 matrix dimension is a multiple of the cooperative 64-wide tile.
// Each thread stages two 16-column groups. Packed codes and scales stream together.
template <Q4Projection F>
inline void q4_stage_expert_tile(device const uchar *w, device const float *s,
                                 uint n0, uint k0, uint n, uint k,
                                 threadgroup bfloat *ws, uint t) {
  if (F == Q4Fp8) {
    q4_stage_fp8_block_tile(w, s, n0, k0, n, k, ws, t);
    return;
  }
  uint row = t >> 1u, half_k = (t & 1u) * 32u;
  uint start = ((n0 + row) * k + k0 + half_k) / Q4_NV_GROUP;
  threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(ws + row * Q4_MOE_MM_TILE + half_k);
#pragma unroll
  for (uint i = 0; i < 2; ++i) {
    uint2 packed = ((device const uint2 *)w)[start + i];
    float sc = fp8(((device const uchar *)s)[start + i]);
    float4 a, b, c, d;
    fp4x8(packed.x, a, b);
    fp4x8(packed.y, c, d);
    dst[i * 4] = bfloat4(a * sc);
    dst[i * 4 + 1] = bfloat4(b * sc);
    dst[i * 4 + 2] = bfloat4(c * sc);
    dst[i * 4 + 3] = bfloat4(d * sc);
  }
}

// Prefill grouped cooperative `matmul2d` `gate + up + SwiGLU`.
// Each `Q4MoeTile` groups up to 64 `(token, k_slot)` pairs sharing one expert.
// Grid: (512 / 64 = 8, ntiles), threadgroup: 128 (4 simdgroups).
template <Q4Projection F>
kernel void q4_moe_up_swiglu_mm(device const Q4ExpertAddr *experts [[buffer(0)]],
                                    device const float *x [[buffer(1)]],
                                    device const uint *ptok [[buffer(2)]],
                                    device const Q4MoeTile *tiles [[buffer(3)]],
                                    device bfloat *pair_inter [[buffer(4)]],
                                    constant Q4MoeMmParam &p [[buffer(5)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat xs[Q4_MOE_MM_TILE * Q4_MOE_MM_TILE];   // 8 KiB
  threadgroup bfloat wsg[Q4_MOE_MM_TILE * Q4_MOE_MM_TILE];  // 8 KiB
  threadgroup bfloat wsu[Q4_MOE_MM_TILE * Q4_MOE_MM_TILE];  // 8 KiB
  if (tg.y >= p.ntiles) return;
  Q4MoeTile tl = tiles[tg.y];
  if (tl.count == 0u) return;
  uint n0 = tg.x * Q4_MOE_MM_TILE;
  Q4ExpertAddr ea = experts[tl.expert];

  constexpr auto desc = matmul2d_descriptor(
      Q4_MOE_MM_TILE, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>, tensor_inline> tx(
      xs, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>());
  tensor<threadgroup bfloat, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>, tensor_inline> twg(
      wsg, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>());
  tensor<threadgroup bfloat, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>, tensor_inline> twu(
      wsu, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>());
  auto cg = op.get_destination_cooperative_tensor<decltype(tx), decltype(twg), float>();
  auto cu = op.get_destination_cooperative_tensor<decltype(tx), decltype(twu), float>();
  for (uint16_t i = 0; i < cg.get_capacity(); i++) {
    if (cg.is_valid_element(i)) cg[i] = 0.0f;
    if (cu.is_valid_element(i)) cu[i] = 0.0f;
  }

  uint mr = t >> 1u;
  uint hk = (t & 1u) * 32u;
  uint tok_id = mr < tl.count ? ptok[tl.start + mr] : 0u;
  for (uint k0 = 0u; k0 < Q4_HIDDEN; k0 += Q4_MOE_MM_TILE) {
    threadgroup bfloat4 *xd = (threadgroup bfloat4 *)(xs + mr * Q4_MOE_MM_TILE + hk);
    if (mr < tl.count) {
      device const float4 *xr = (device const float4 *)(x + (ulong)tok_id * Q4_HIDDEN + k0 + hk);
      for (uint j = 0u; j < 8u; j++) xd[j] = bfloat4(xr[j]);
    } else {
      for (uint j = 0u; j < 8u; j++) xd[j] = bfloat4(bfloat(0.0f));
    }
    q4_stage_expert_tile<F>(ea.w_gate, ea.s_gate, n0, k0, Q4_MOE_INTER, Q4_HIDDEN, wsg, t);
    q4_stage_expert_tile<F>(ea.w_up, ea.s_up, n0, k0, Q4_MOE_INTER, Q4_HIDDEN, wsu, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, twg, cg);
    op.run(tx, twu, cu);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint16_t i = 0; i < cg.get_capacity(); i++) {
    if (cg.is_valid_element(i)) {
      auto at = cg.get_multidimensional_index(i);
      uint col = n0 + at[0], row = at[1];
      if (row < tl.count && col < Q4_MOE_INTER) {
        float gv = bf(F == Q4Nvfp4 ? cg[i] * ea.factor.x : cg[i]);
        float uv = bf(F == Q4Nvfp4 ? cu[i] * ea.factor.y : cu[i]);
        pair_inter[(ulong)(tl.start + row) * Q4_MOE_INTER + col] = bfloat(bf(bf(q4_silu(gv)) * uv));
      }
    }
  }
}

// Prefill grouped cooperative `matmul2d` `down_proj` scaled by routing weight `pw`.
// Grid: (2048 / 64 = 32, ntiles), threadgroup: 128 (4 simdgroups).
template <Q4Projection F>
kernel void q4_moe_down_mm(device const Q4ExpertAddr *experts [[buffer(0)]],
                               device const bfloat *pair_inter [[buffer(1)]],
                               device const float *pw [[buffer(2)]],
                               device const Q4MoeTile *tiles [[buffer(3)]],
                               device float *pair_out [[buffer(4)]],
                               constant Q4MoeMmParam &p [[buffer(5)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat xs[Q4_MOE_MM_TILE * Q4_MOE_MM_TILE];  // 8 KiB
  threadgroup bfloat ws[Q4_MOE_MM_TILE * Q4_MOE_MM_TILE];  // 8 KiB
  if (tg.y >= p.ntiles) return;
  Q4MoeTile tl = tiles[tg.y];
  if (tl.count == 0u) return;
  uint n0 = tg.x * Q4_MOE_MM_TILE;
  Q4ExpertAddr ea = experts[tl.expert];

  constexpr auto desc = matmul2d_descriptor(
      Q4_MOE_MM_TILE, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>, tensor_inline> tx(
      xs, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>());
  tensor<threadgroup bfloat, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>, tensor_inline> tw(
      ws, extents<int32_t, Q4_MOE_MM_TILE, Q4_MOE_MM_TILE>());
  auto c = op.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++) {
    if (c.is_valid_element(i)) c[i] = 0.0f;
  }

  uint mr = t >> 1u;
  uint hk = (t & 1u) * 32u;
  for (uint k0 = 0u; k0 < Q4_MOE_INTER; k0 += Q4_MOE_MM_TILE) {
    threadgroup bfloat4 *xd = (threadgroup bfloat4 *)(xs + mr * Q4_MOE_MM_TILE + hk);
    if (mr < tl.count) {
      device const bfloat4 *hr =
          (device const bfloat4 *)(pair_inter + (ulong)(tl.start + mr) * Q4_MOE_INTER + k0 + hk);
      for (uint j = 0u; j < 8u; j++) xd[j] = hr[j];
    } else {
      for (uint j = 0u; j < 8u; j++) xd[j] = bfloat4(bfloat(0.0f));
    }
    q4_stage_expert_tile<F>(ea.w_down, ea.s_down, n0, k0, Q4_HIDDEN, Q4_MOE_INTER, ws, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint16_t i = 0; i < c.get_capacity(); i++) {
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = n0 + at[0], row = at[1];
      if (row < tl.count && col < Q4_HIDDEN) {
        uint pidx = tl.start + row;
        float value = F == Q4Nvfp4 ? c[i] * ea.factor.z : c[i];
        pair_out[(ulong)pidx * Q4_HIDDEN + col] = bf(bf(value) * pw[pidx]);
      }
    }
  }
}

// Resolve the format once at load time. BF16 serves the one-token draft only.
#define Q4_EXPERT_KERNELS(name) \
  typedef decltype(q4_moe_##name<Q4Fp8>) q4_moe_##name##_t; \
  template [[host_name("q4_moe_fp8_" #name)]] kernel q4_moe_##name##_t q4_moe_##name<Q4Fp8>; \
  template [[host_name("q4_moe_nvfp4_" #name)]] kernel q4_moe_##name##_t q4_moe_##name<Q4Nvfp4>;

Q4_EXPERT_KERNELS(up_swiglu_mv)
Q4_EXPERT_KERNELS(down_reduce_mv)
Q4_EXPERT_KERNELS(up_swiglu_mm)
Q4_EXPERT_KERNELS(down_mm)
#undef Q4_EXPERT_KERNELS
template [[host_name("q4_moe_bf16_up_swiglu_mv")]] kernel q4_moe_up_swiglu_mv_t q4_moe_up_swiglu_mv<Q4Bf16>;
template [[host_name("q4_moe_bf16_down_reduce_mv")]] kernel q4_moe_down_reduce_mv_t q4_moe_down_reduce_mv<Q4Bf16>;

// Prefill MoE gather-reduce + gated shared expert + 4-stream HC residual inject.
// `tok_pairs[row * 8 + k]` gives the grouped pair index of `(row, k)`.
// Grid: (ceil(dim / 256), rows), threadgroup: 256.
kernel void q4_moe_combine_inject(device const float *pair_out [[buffer(0)]],
                                  device const uint *tok_pairs [[buffer(1)]],
                                  device const float *shared_out [[buffer(2)]],
                                  device const float *shared_gate [[buffer(3)]],
                                  device const float *inj [[buffer(4)]],
                                  device float *h [[buffer(5)]],
                                  constant Q4MoeCombineParam &p [[buffer(6)]],
                                  uint2 g [[thread_position_in_grid]]) {
  uint d = g.x, row = g.y;
  if (d >= p.dim || row >= p.rows) return;
  float y = 0.0f;
  ulong pbase = (ulong)row * Q4_TOPK;
  for (uint k = 0u; k < Q4_TOPK; k++) {
    uint pidx = tok_pairs[pbase + k];
    y = bf(y + pair_out[(ulong)pidx * p.dim + d]);
  }
  float sg_w = bf(sigm(shared_gate[row]));
  y = bf(y + bf(sg_w * shared_out[(ulong)row * p.dim + d]));
  ulong hbase = (ulong)row * (p.dim * p.hc) + d;
  ulong ibase = (ulong)row * p.hc;
  for (uint s = 0u; s < p.hc; s++) {
    h[hbase + (ulong)s * p.dim] = bf(h[hbase + (ulong)s * p.dim] + bf(y * inj[ibase + s]));
  }
}

// ---- MTP combine ----

// Combines projected token embedding `[rows, dim]` with per-stream projected
// hidden states `[rows, hc, dim]` into `[rows, hc, dim]`.
// Grid: (ceil(dim / 256), rows), threadgroup: 256.
kernel void q4_mtp_combine(device const float *e_proj [[buffer(0)]],
                           device const float *h_proj [[buffer(1)]],
                           device float *out [[buffer(2)]],
                           constant Q4MtpCombineParam &p [[buffer(3)]],
                           uint2 g [[thread_position_in_grid]]) {
  uint d = g.x, row = g.y;
  if (d >= p.dim || row >= p.rows) return;
  float ev = e_proj[(ulong)row * p.dim + d];
  ulong base = (ulong)row * (p.dim * p.hc) + d;
  for (uint s = 0u; s < p.hc; s++) {
    ulong idx = base + (ulong)s * p.dim;
    out[idx] = bf(ev + h_proj[idx]);
  }
}
