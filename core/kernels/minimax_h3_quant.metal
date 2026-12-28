// ---- MiniMax-H3 quantized linear and embedding kernels ----
//
// NVFP4 weights (Qwen3-VL text encoder): packed hi-nibble-first FP4 E2M1 codes
// with unswizzled row-major FP8 E4M3 block-16 scales, a scalar weight_scale_2,
// and an optional BF16 per-channel pre_quant_scale applied to activations.
//
// INT8-ConvRot weights (MiniMax-H3 DiT): block-256 regular Hadamard rotation
// (H_4^{\otimes 4} / 16) followed by per-row INT8 quantization and native
// int8 x int8 -> int32 matrix multiplication.

// Parameters for converting FP32 activations to padded BF16 rows, with an
// optional BF16 per-channel pre_quant_scale.
struct MinimaxH3Bf16X {
  uint m, k, lda, has_scale;
};

// Parameters for NVFP4 matrix multiplication: y[m, n] = (xb @ W^T) * scale2.
struct MinimaxH3Nvfp4MM {
  uint m, n, k, ldy;
  float scale2;
};

// Parameters for fused ConvRot block-256 Hadamard rotation and per-row INT8
// activation quantization.
struct MinimaxH3ConvRot {
  uint m, k, lda;
};

// Parameters for fused chunked SwiGLU + ConvRot block-256 Hadamard + INT8
// quantization: input rows have 2 * k floats (gate, up); output has k int8s.
struct MinimaxH3SwigluConvRot {
  uint m, k;
};

// Parameters for fused RMSNorm + ConvRot block-256 Hadamard + INT8
// quantization over m rows of width k.
struct MinimaxH3RmsNormConvRot {
  uint m, k;
  float eps;
};

// Parameters for INT8 matrix multiplication with per-row and per-column FP32
// scales and optional FP32 bias.
struct MinimaxH3Int8MM {
  uint m, n, k, ldy, has_bias;
};

// Minimum per-row activation scale matching comfy-kitchen's quantize_int8_rowwise.
constant constexpr float MINIMAX_H3_INT8_SCALE_MIN = 1e-30f;

// Signed 8-bit integer clamp bounds for per-row INT8 activation quantization.
constant constexpr float MINIMAX_H3_INT8_MIN = -128.0f,
                         MINIMAX_H3_INT8_MAX = 127.0f;

// Normalization factor 1 / sqrt(4) applied at each 4-point regular Hadamard step.
constant constexpr float MINIMAX_H3_H4_NORM = 0.5f;

// Apple GPU simdgroup width, lane mask, shift, and max simdgroups per 1024-thread group.
constant constexpr uint MINIMAX_H3_SIMD_WIDTH = 32,
                        MINIMAX_H3_SIMD_MASK = MINIMAX_H3_SIMD_WIDTH - 1,
                        MINIMAX_H3_SIMD_SHIFT = 5,
                        MINIMAX_H3_TG_MAX_SGROUPS = 32;

// Simdgroups participating in one cooperative matrix multiply tile.
constant constexpr uint MINIMAX_H3_MM_SGROUPS = 4;

// Matrix tile dimensions: 128-row NVFP4/INT8 tile (two 64-row NVFP4 subtiles),
// 64 columns wide, and 8 N-tiles per L2-coherent 1D swizzle group.
constant constexpr uint MINIMAX_H3_TILE_M = 128,
                        MINIMAX_H3_SUBTILE_M = 64,
                        MINIMAX_H3_TILE_N = 64,
                        MINIMAX_H3_TILE_K = 64,
                        MINIMAX_H3_MM_SWIZZLE_N = 8;

// NVFP4 weight packing: two 4-bit codes per byte, 16 weights per FP8 E4M3 scale,
// and 32 weights (two blocks) loaded per thread in a 128-thread tile loader.
constant constexpr uint MINIMAX_H3_NVFP4_PER_BYTE = 2,
                        MINIMAX_H3_NVFP4_BLOCK = 16,
                        MINIMAX_H3_NVFP4_CHUNK = 32;

// ConvRot regular Hadamard group of 256 values: 8 values per lane across 32
// lanes, and up to 8 groups cached per simdgroup in registers for single-pass
// quantization (8 simdgroups x 8 groups x 256 = 16384 columns).
constant constexpr uint MINIMAX_H3_CONVROT_GROUP = 256,
                        MINIMAX_H3_CONVROT_GROUP_SHIFT = 8,
                        MINIMAX_H3_CONVROT_PER_LANE =
                            MINIMAX_H3_CONVROT_GROUP / MINIMAX_H3_SIMD_WIDTH,
                        MINIMAX_H3_CONVROT_MAX_REG_GROUPS = 8;

// Number of spatial-temporal position axes (time, height, width) in 3D RoPE and MRoPE.
constant constexpr uint MINIMAX_H3_POS_AXES = 3;

// Number of projections (Q, K, V) packed into one fused QKV tensor.
constant constexpr uint MINIMAX_H3_QKV_PARTS = 3;

// Elements processed per vectorized float4/bfloat4/half4 load or store.
constant constexpr uint MINIMAX_H3_VEC4_WIDTH = 4;

// Converts m rows of k FP32 activations into BF16 rows (zeroing padded rows
// past m), optionally multiplying each channel by a BF16 pre_quant_scale.
// Thread x: group of 4 columns; thread y: output row up to padded_m.
kernel void minimax_h3_x_bf16(device const float4 *x [[buffer(0)]],
                              device const ushort *scale [[buffer(1)]],
                              device bfloat4 *y [[buffer(2)]],
                              constant MinimaxH3Bf16X &p [[buffer(3)]],
                              uint2 i [[thread_position_in_grid]]) {
  uint col4 = i.x, row = i.y;
  uint k4 = p.k / MINIMAX_H3_VEC4_WIDTH;
  if (col4 >= k4) return;
  if (row >= p.m) {
    y[row * k4 + col4] = bfloat4(0);
    return;
  }
  float4 v = x[row * (p.lda / MINIMAX_H3_VEC4_WIDTH) + col4];
  if (p.has_scale) {
    uint2 q = *(device const uint2 *)(scale + col4 * MINIMAX_H3_VEC4_WIDTH);
    v *= bf16x4(q);
  }
  y[row * k4 + col4] = bfloat4(v);
}

// Unpacks 8 hi-nibble-first FP4 E2M1 codes from a 32-bit word into two float4s.
// Byte b holds even column in its high nibble and odd column in its low nibble.
inline void minimax_h3_fp4x8_hi(uint u, thread float4 &a, thread float4 &b) {
  a = float4(fp4((u >> 4) & 0xFu), fp4(u & 0xFu),
             fp4((u >> 12) & 0xFu), fp4((u >> 8) & 0xFu));
  b = float4(fp4((u >> 20) & 0xFu), fp4((u >> 16) & 0xFu),
             fp4((u >> 28) & 0xFu), fp4((u >> 24) & 0xFu));
}

// Use a 16-row matrix for prompt or suffix rows that fit a short product.
constant constexpr uint MINIMAX_H3_SHORT_ROWS = 16;

// One or two 16-weight NVFP4 blocks loaded by a thread.
struct MinimaxH3Nvfp4Chunk {
  // Packed E2M1 codes. A single block uses the first two words.
  uint4 q;
  // E4M3 scale for each block.
  float s0, s1;
};

// A narrower output tile assigns one block to each of the same 128 threads.
constant constexpr uint MINIMAX_H3_NVFP4_NARROW_N = MINIMAX_H3_TILE_N / 2;

// Read packed weights and scales in row-major order, filling out-of-range columns with zero.
template <bool Narrow>
inline MinimaxH3Nvfp4Chunk minimax_h3_nvfp4_load(device const uchar *w,
                                                 device const uchar *s,
                                                 uint n0, uint n, uint k,
                                                 uint k0, uint t) {
  constexpr uint values = Narrow ? MINIMAX_H3_NVFP4_BLOCK : MINIMAX_H3_NVFP4_CHUNK;
  constexpr uint lanes = MINIMAX_H3_TILE_K / values;
  static_assert(lanes * (Narrow ? MINIMAX_H3_NVFP4_NARROW_N : MINIMAX_H3_TILE_N) ==
                    MINIMAX_H3_MM_SGROUPS * MINIMAX_H3_SIMD_WIDTH,
                "each lane must unpack one contiguous chunk");
  uint r = n0 + t / lanes;
  uint j = k0 + (t % lanes) * values;
  MinimaxH3Nvfp4Chunk c = {};
  if (r < n && j < k) {
    device const uchar *codes = w + ((ulong)r * k + j) / MINIMAX_H3_NVFP4_PER_BYTE;
    device const uchar *scales = s + ((ulong)r * k + j) / MINIMAX_H3_NVFP4_BLOCK;
    c.s0 = fp8(scales[0]);
    if constexpr (Narrow) {
      c.q.xy = *(device const uint2 *)codes;
    } else {
      c.q = *(device const uint4 *)codes;
      c.s1 = fp8(scales[1]);
    }
  }
  return c;
}

// Each FP4 value times its FP8 scale is representable in BF16.
template <bool Narrow>
inline void minimax_h3_nvfp4_store(threadgroup bfloat *ws,
                                   MinimaxH3Nvfp4Chunk c, uint t) {
  constexpr uint values = Narrow ? MINIMAX_H3_NVFP4_BLOCK : MINIMAX_H3_NVFP4_CHUNK;
  threadgroup bfloat4 *d = (threadgroup bfloat4 *)(ws + t * values);
  float4 a, b;
  minimax_h3_fp4x8_hi(c.q.x, a, b);
  d[0] = bfloat4(a * c.s0);
  d[1] = bfloat4(b * c.s0);
  minimax_h3_fp4x8_hi(c.q.y, a, b);
  d[2] = bfloat4(a * c.s0);
  d[3] = bfloat4(b * c.s0);
  if constexpr (!Narrow) {
    minimax_h3_fp4x8_hi(c.q.z, a, b);
    d[4] = bfloat4(a * c.s1);
    d[5] = bfloat4(b * c.s1);
    minimax_h3_fp4x8_hi(c.q.w, a, b);
    d[6] = bfloat4(a * c.s1);
    d[7] = bfloat4(b * c.s1);
  }
}

// Keep the reduction width fixed. Wider tiles share their weights across two row groups.
template <uint Rows, bool Narrow>
inline void minimax_h3_nvfp4_product(
    device const uchar *w, device const uchar *s, device const bfloat *x, device float *y,
    constant MinimaxH3Nvfp4MM &p, uint2 tg, uint t, threadgroup bfloat *ws) {
  constexpr uint Cols = Narrow ? MINIMAX_H3_NVFP4_NARROW_N : MINIMAX_H3_TILE_N;
  constexpr auto desc =
      matmul2d_descriptor(Rows, Cols, MINIMAX_H3_TILE_K, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<MINIMAX_H3_MM_SGROUPS>> op;
  uint padded_m = (p.m + MINIMAX_H3_TILE_M - 1) / MINIMAX_H3_TILE_M *
                  MINIMAX_H3_TILE_M;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      (device bfloat *)x, dextents<int32_t, 2>(p.k, padded_m));
  using Shape = extents<int32_t, MINIMAX_H3_TILE_K, Cols>;
  tensor<threadgroup bfloat, Shape, tensor_inline> tw(ws, Shape());
  using Input = decltype(tx.slice(0, 0));
  auto c0 = op.template get_destination_cooperative_tensor<Input, decltype(tw), float>();
  auto c1 = op.template get_destination_cooperative_tensor<Input, decltype(tw), float>();
  for (uint16_t i = 0; i < c0.get_capacity(); i++)
    if (c0.is_valid_element(i)) {
      c0[i] = 0;
      if constexpr (!Narrow) c1[i] = 0;
    }
  uint m0 = tg.y * (Narrow ? MINIMAX_H3_SUBTILE_M : MINIMAX_H3_TILE_M);
  uint n0 = tg.x * Cols;
  auto wc = minimax_h3_nvfp4_load<Narrow>(w, s, n0, p.n, p.k, 0, t);
  for (uint k0 = 0; k0 < p.k; k0 += MINIMAX_H3_TILE_K) {
    minimax_h3_nvfp4_store<Narrow>(ws, wc, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + MINIMAX_H3_TILE_K < p.k)
      wc = minimax_h3_nvfp4_load<Narrow>(w, s, n0, p.n, p.k, k0 + MINIMAX_H3_TILE_K, t);
    auto a = tx.slice(k0, m0);
    op.run(a, tw, c0);
    if (!Narrow && m0 + Rows < p.m) {
      auto b = tx.slice(k0, m0 + Rows);
      op.run(b, tw, c1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint16_t i = 0; i < c0.get_capacity(); i++)
    if (c0.is_valid_element(i)) {
      auto at = c0.get_multidimensional_index(i);
      uint col = n0 + at[0];
      if (col >= p.n) continue;
      uint row0 = m0 + at[1];
      if (row0 < p.m) y[row0 * p.ldy + col] = c0[i] * p.scale2;
      uint row1 = row0 + Rows;
      if (!Narrow && row1 < p.m) y[row1 * p.ldy + col] = c1[i] * p.scale2;
    }
}

// Reuse the unpacked weights for two groups of rows on wide projections.
kernel void minimax_h3_mm_nvfp4(device const uchar *w [[buffer(0)]],
                                device const uchar *s [[buffer(1)]],
                                device const bfloat *x [[buffer(2)]],
                                device float *y [[buffer(3)]],
                                constant MinimaxH3Nvfp4MM &p [[buffer(4)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat ws[MINIMAX_H3_TILE_N * MINIMAX_H3_TILE_K];
  minimax_h3_nvfp4_product<MINIMAX_H3_SUBTILE_M, false>(w, s, x, y, p, tg, t, ws);
}

// Match the matrix height to the remaining prompt rows. Inputs retain 128-row padding.
kernel void minimax_h3_mm_nvfp4_narrow(device const uchar *w [[buffer(0)]],
                                       device const uchar *s [[buffer(1)]],
                                       device const bfloat *x [[buffer(2)]],
                                       device float *y [[buffer(3)]],
                                       constant MinimaxH3Nvfp4MM &p [[buffer(4)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat ws[MINIMAX_H3_NVFP4_NARROW_N * MINIMAX_H3_TILE_K];
  uint rows = p.m - tg.y * MINIMAX_H3_SUBTILE_M;
  if (rows <= MINIMAX_H3_SHORT_ROWS)
    minimax_h3_nvfp4_product<MINIMAX_H3_SHORT_ROWS, true>(w, s, x, y, p, tg, t, ws);
  else if (rows <= MINIMAX_H3_SUBTILE_M / 2)
    minimax_h3_nvfp4_product<MINIMAX_H3_SUBTILE_M / 2, true>(w, s, x, y, p, tg, t, ws);
  else
    minimax_h3_nvfp4_product<MINIMAX_H3_SUBTILE_M, true>(w, s, x, y, p, tg, t, ws);
}

// Applies one normalized 4-point regular Hadamard H_4 / sqrt(4) in place:
// [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] * 0.5.
inline void minimax_h3_h4(thread float &a, thread float &b,
                          thread float &c, thread float &d) {
  float s = MINIMAX_H3_H4_NORM * (a + b + c + d);
  float r0 = s - d, r1 = s - c, r2 = s - b, r3 = s - a;
  a = r0;
  b = r1;
  c = r2;
  d = r3;
}

// Applies the 256-point ConvRot regular Hadamard (H_4^{\otimes 4} / 16) across
// a 32-lane simdgroup where lane holds indices lane + 32 * j (j = 0..7).
inline void minimax_h3_hadamard256(thread float v[MINIMAX_H3_CONVROT_PER_LANE],
                                   uint lane) {
  // Stage 1: stride 64 (in-register across the two groups of four values).
  minimax_h3_h4(v[0], v[2], v[4], v[6]);
  minimax_h3_h4(v[1], v[3], v[5], v[7]);

  // Stage 2: stride 16 (pairs lane with lane ^ 16 across even/odd register pairs).
  constexpr uint half_simd = MINIMAX_H3_SIMD_WIDTH / 2u;
  bool lo = lane < half_simd;
  for (uint q = 0; q < MINIMAX_H3_CONVROT_PER_LANE / 2u; q++) {
    float a = v[2 * q], b = v[2 * q + 1];
    float pa = simd_shuffle_xor(a, half_simd);
    float pb = simd_shuffle_xor(b, half_simd);
    float p0 = lo ? a : pa, p1 = lo ? pa : a;
    float p2 = lo ? b : pb, p3 = lo ? pb : b;
    float s = MINIMAX_H3_H4_NORM * (p0 + p1 + p2 + p3);
    v[2 * q] = s - pb;
    v[2 * q + 1] = s - pa;
  }

  // The final subtraction uses the opposite lane in each four-lane set.
  // Flip the two stride-4 bits for stage 3 and the two low bits for stage 4.
  constexpr uint stride4_mask = 0b1100u;
  uint base4 = lane & ~stride4_mask;
  for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
    float p0 = simd_shuffle(v[j], base4);
    float p1 = simd_shuffle(v[j], base4 + 4u);
    float p2 = simd_shuffle(v[j], base4 + 8u);
    float p3 = simd_shuffle(v[j], base4 + 12u);
    float s = MINIMAX_H3_H4_NORM * (p0 + p1 + p2 + p3);
    v[j] = s - simd_shuffle_xor(v[j], stride4_mask);
  }

  // Stage 4 uses contiguous quads.
  constexpr uint quad_mask = 0b11u;
  for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
    float p0 = quad_shuffle(v[j], 0u);
    float p1 = quad_shuffle(v[j], 1u);
    float p2 = quad_shuffle(v[j], 2u);
    float p3 = quad_shuffle(v[j], 3u);
    float s = MINIMAX_H3_H4_NORM * (p0 + p1 + p2 + p3);
    v[j] = s - quad_shuffle_xor(v[j], quad_mask);
  }
}

// The optional SwiGLU input consists of the gate followed by the value.
inline float minimax_h3_activation(device const float *src, uint c, uint k,
                                   bool gated) {
  float v = src[c];
  return gated ? v / (1.0f + exp(-v)) * src[k + c] : v;
}

// Rotate each group of 256 channels and quantize per row. The adapter sees
// the unrotated input rounded to BF16, including the result of SwiGLU when
// enabled. The INT8 and BF16 workspaces have different row alignments.
template <bool Save, bool Gated>
inline void minimax_h3_pack_rot(
    device const float *in, device int8_t *xq, device float *xscale,
    MinimaxH3ConvRot p, device bfloat *xb, uint bf16_rows,
    uint row, uint t, uint nt, threadgroup float *tmp) {
  device int8_t *dst = xq + (ulong)row * p.k;
  if (row >= p.m) {
    for (uint c = t; c < p.k; c += nt) {
      dst[c] = 0;
      if (Save && row < bf16_rows) xb[(ulong)row * p.k + c] = bfloat(0);
    }
    return;
  }
  uint lane = t & MINIMAX_H3_SIMD_MASK;
  uint sg = t >> MINIMAX_H3_SIMD_SHIFT;
  uint nsg = nt >> MINIMAX_H3_SIMD_SHIFT;
  uint ngroups = p.k >> MINIMAX_H3_CONVROT_GROUP_SHIFT;
  device const float *src = in + (ulong)row * p.lda;

  if (ngroups <= nsg * MINIMAX_H3_CONVROT_MAX_REG_GROUPS) {
    float reg[MINIMAX_H3_CONVROT_MAX_REG_GROUPS][MINIMAX_H3_CONVROT_PER_LANE];
    float amax = 0.0f;
    for (uint idx = 0; idx < MINIMAX_H3_CONVROT_MAX_REG_GROUPS; idx++) {
      uint g = sg + idx * nsg;
      if (g < ngroups) {
        uint base = g * MINIMAX_H3_CONVROT_GROUP;
        for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
          uint c = base + lane + j * MINIMAX_H3_SIMD_WIDTH;
          float v = minimax_h3_activation(src, c, p.k, Gated);
          if (Save) xb[(ulong)row * p.k + c] = bfloat(v);
          reg[idx][j] = v;
        }
        minimax_h3_hadamard256(reg[idx], lane);
        for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++)
          amax = max(amax, fabs(reg[idx][j]));
      }
    }
    float row_max = tg_max(amax, tmp, t, nt);
    float scale =
        max(row_max / MINIMAX_H3_INT8_MAX, MINIMAX_H3_INT8_SCALE_MIN);
    if (t == 0) xscale[row] = scale;
    float inv_scale = 1.0f / scale;
    for (uint idx = 0; idx < MINIMAX_H3_CONVROT_MAX_REG_GROUPS; idx++) {
      uint g = sg + idx * nsg;
      if (g < ngroups) {
        device int8_t *dp = dst + g * MINIMAX_H3_CONVROT_GROUP;
        for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
          float q = clamp(rint(reg[idx][j] * inv_scale), MINIMAX_H3_INT8_MIN,
                          MINIMAX_H3_INT8_MAX);
          dp[lane + j * MINIMAX_H3_SIMD_WIDTH] = int8_t(int(q));
        }
      }
    }
    return;
  }

  // Rows wider than the register cache need a second pass after reduction.
  float amax = 0.0f;
  for (uint g = sg; g < ngroups; g += nsg) {
    uint base = g * MINIMAX_H3_CONVROT_GROUP;
    float v[MINIMAX_H3_CONVROT_PER_LANE];
    for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
      uint c = base + lane + j * MINIMAX_H3_SIMD_WIDTH;
      v[j] = minimax_h3_activation(src, c, p.k, Gated);
      if (Save) xb[(ulong)row * p.k + c] = bfloat(v[j]);
    }
    minimax_h3_hadamard256(v, lane);
    for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++)
      amax = max(amax, fabs(v[j]));
  }
  float row_max = tg_max(amax, tmp, t, nt);
  float scale = max(row_max / MINIMAX_H3_INT8_MAX, MINIMAX_H3_INT8_SCALE_MIN);
  if (t == 0) xscale[row] = scale;
  float inv_scale = 1.0f / scale;
  for (uint g = sg; g < ngroups; g += nsg) {
    uint base = g * MINIMAX_H3_CONVROT_GROUP;
    device int8_t *dp = dst + base;
    float v[MINIMAX_H3_CONVROT_PER_LANE];
    for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
      uint c = base + lane + j * MINIMAX_H3_SIMD_WIDTH;
      v[j] = minimax_h3_activation(src, c, p.k, Gated);
    }
    minimax_h3_hadamard256(v, lane);
    for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
      float q = clamp(rint(v[j] * inv_scale), MINIMAX_H3_INT8_MIN,
                      MINIMAX_H3_INT8_MAX);
      dp[lane + j * MINIMAX_H3_SIMD_WIDTH] = int8_t(int(q));
    }
  }
}

// Plain FP32 rows. The source stride can exceed the active channel count.
kernel void minimax_h3_convrot_quant_i8(device const float *x [[buffer(0)]],
                                        device int8_t *xq [[buffer(1)]],
                                        device float *xscale [[buffer(2)]],
                                        constant MinimaxH3ConvRot &p [[buffer(3)]],
                                        uint row [[threadgroup_position_in_grid]],
                                        uint t [[thread_index_in_threadgroup]],
                                        uint nt [[threads_per_threadgroup]]) {
  threadgroup float tmp[MINIMAX_H3_TG_MAX_SGROUPS];
  minimax_h3_pack_rot<false, false>(x, xq, xscale, p, nullptr, 0, row, t, nt, tmp);
}

// The decoder and unadapted denoiser consume only the INT8 output.
kernel void minimax_h3_swiglu_convrot(device const float *in [[buffer(0)]],
                                      device int8_t *xq [[buffer(1)]],
                                      device float *xscale [[buffer(2)]],
                                      constant MinimaxH3SwigluConvRot &p [[buffer(3)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint t [[thread_index_in_threadgroup]],
                                      uint nt [[threads_per_threadgroup]]) {
  threadgroup float tmp[MINIMAX_H3_TG_MAX_SGROUPS];
  MinimaxH3ConvRot rp = {p.m, p.k, 2u * p.k};
  minimax_h3_pack_rot<false, true>(in, xq, xscale, rp, nullptr, 0, row, t, nt, tmp);
}

// A full denoiser block consumes both projections of the same input.
struct MinimaxH3AdapterInput {
  uint m, k, bf16_rows, swiglu;
};

kernel void minimax_h3_adapter_input(
    device const float *x [[buffer(0)]], device int8_t *xq [[buffer(1)]],
    device float *xscale [[buffer(2)]], device bfloat *xb [[buffer(3)]],
    constant MinimaxH3AdapterInput &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float tmp[MINIMAX_H3_TG_MAX_SGROUPS];
  MinimaxH3ConvRot rp = {p.m, p.k, p.swiglu ? 2u * p.k : p.k};
  if (p.swiglu)
    minimax_h3_pack_rot<true, true>(x, xq, xscale, rp, xb, p.bf16_rows, row, t, nt, tmp);
  else
    minimax_h3_pack_rot<true, false>(x, xq, xscale, rp, xb, p.bf16_rows, row, t, nt, tmp);
}

// Fused RMSNorm + ConvRot block-256 Hadamard + per-row INT8 quantization
// (zeroing padded rows past m). Reads x once into registers when
// k <= nsg * 2048. Dispatched with one 256-thread group per row up to padded_m.
kernel void minimax_h3_rmsnorm_convrot(device const float *x [[buffer(0)]],
                                       device const float *w [[buffer(1)]],
                                       device int8_t *xq [[buffer(2)]],
                                       device float *xscale [[buffer(3)]],
                                       constant MinimaxH3RmsNormConvRot &p [[buffer(4)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint t [[thread_index_in_threadgroup]],
                                       uint nt [[threads_per_threadgroup]]) {
  device int8_t *dst = xq + (ulong)row * p.k;
  if (row >= p.m) {
    for (uint c = t; c < p.k; c += nt) dst[c] = 0;
    return;
  }
  threadgroup float tmp[MINIMAX_H3_TG_MAX_SGROUPS];
  uint lane = t & MINIMAX_H3_SIMD_MASK;
  uint sg = t >> MINIMAX_H3_SIMD_SHIFT;
  uint nsg = nt >> MINIMAX_H3_SIMD_SHIFT;
  uint ngroups = p.k >> MINIMAX_H3_CONVROT_GROUP_SHIFT;
  device const float *xr = x + (ulong)row * p.k;

  if (ngroups <= nsg * MINIMAX_H3_CONVROT_MAX_REG_GROUPS) {
    float reg[MINIMAX_H3_CONVROT_MAX_REG_GROUPS][MINIMAX_H3_CONVROT_PER_LANE];
    float ss = 0.0f;
    for (uint idx = 0; idx < MINIMAX_H3_CONVROT_MAX_REG_GROUPS; idx++) {
      uint g = sg + idx * nsg;
      if (g < ngroups) {
        device const float *gp = xr + g * MINIMAX_H3_CONVROT_GROUP;
        for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
          float v = gp[lane + j * MINIMAX_H3_SIMD_WIDTH];
          reg[idx][j] = v;
          ss += v * v;
        }
      }
    }
    float inv_rms = rsqrt(tg_sum(ss, tmp, t, nt) / float(p.k) + p.eps);
    float amax = 0.0f;
    for (uint idx = 0; idx < MINIMAX_H3_CONVROT_MAX_REG_GROUPS; idx++) {
      uint g = sg + idx * nsg;
      if (g < ngroups) {
        uint base = g * MINIMAX_H3_CONVROT_GROUP;
        for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
          uint c = base + lane + j * MINIMAX_H3_SIMD_WIDTH;
          reg[idx][j] = w[c] * (reg[idx][j] * inv_rms);
        }
        minimax_h3_hadamard256(reg[idx], lane);
        for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++)
          amax = max(amax, fabs(reg[idx][j]));
      }
    }
    float row_max = tg_max(amax, tmp, t, nt);
    float scale =
        max(row_max / MINIMAX_H3_INT8_MAX, MINIMAX_H3_INT8_SCALE_MIN);
    if (t == 0) xscale[row] = scale;
    float inv_scale = 1.0f / scale;
    for (uint idx = 0; idx < MINIMAX_H3_CONVROT_MAX_REG_GROUPS; idx++) {
      uint g = sg + idx * nsg;
      if (g < ngroups) {
        device int8_t *dp = dst + g * MINIMAX_H3_CONVROT_GROUP;
        for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
          float q = clamp(rint(reg[idx][j] * inv_scale), MINIMAX_H3_INT8_MIN,
                          MINIMAX_H3_INT8_MAX);
          dp[lane + j * MINIMAX_H3_SIMD_WIDTH] = int8_t(int(q));
        }
      }
    }
    return;
  }

  float ss = 0.0f;
  for (uint c = t; c < p.k; c += nt) ss += xr[c] * xr[c];
  float inv_rms = rsqrt(tg_sum(ss, tmp, t, nt) / float(p.k) + p.eps);
  float amax = 0.0f;
  for (uint g = sg; g < ngroups; g += nsg) {
    uint base = g * MINIMAX_H3_CONVROT_GROUP;
    float v[MINIMAX_H3_CONVROT_PER_LANE];
    for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
      uint c = base + lane + j * MINIMAX_H3_SIMD_WIDTH;
      v[j] = w[c] * (xr[c] * inv_rms);
    }
    minimax_h3_hadamard256(v, lane);
    for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++)
      amax = max(amax, fabs(v[j]));
  }
  float row_max = tg_max(amax, tmp, t, nt);
  float scale = max(row_max / MINIMAX_H3_INT8_MAX, MINIMAX_H3_INT8_SCALE_MIN);
  if (t == 0) xscale[row] = scale;
  float inv_scale = 1.0f / scale;
  for (uint g = sg; g < ngroups; g += nsg) {
    uint base = g * MINIMAX_H3_CONVROT_GROUP;
    device int8_t *dp = dst + base;
    float v[MINIMAX_H3_CONVROT_PER_LANE];
    for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
      uint c = base + lane + j * MINIMAX_H3_SIMD_WIDTH;
      v[j] = w[c] * (xr[c] * inv_rms);
    }
    minimax_h3_hadamard256(v, lane);
    for (uint j = 0; j < MINIMAX_H3_CONVROT_PER_LANE; j++) {
      float q = clamp(rint(v[j] * inv_scale), MINIMAX_H3_INT8_MIN,
                      MINIMAX_H3_INT8_MAX);
      dp[lane + j * MINIMAX_H3_SIMD_WIDTH] = int8_t(int(q));
    }
  }
}

// Form W @ X^T. The first coordinate is the activation row in both output formats.
template <uint Rows, typename Result, typename Weights, typename Input>
inline auto minimax_h3_transposed_tile(thread Weights &w, thread Input &x) {
  constexpr auto desc = matmul2d_descriptor(
      MINIMAX_H3_TILE_N, Rows, static_cast<int>(dynamic_extent), false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<MINIMAX_H3_MM_SGROUPS>> op;
  auto c = op.template get_destination_cooperative_tensor<Weights, Input, Result>();
  op.run(w, x, c);
  return c;
}

// Channel scaling can be constant for a decoder or selected by the denoiser's timestep.
struct MinimaxH3Residual {
  // Per-channel multiplier, or null for an ordinary projection.
  device const float *scale;
  // Modulation row per token, or null for a shared scale vector.
  device const uint *rows;
  // Distance between modulation rows in floats.
  uint stride;
};

// Most INT8 tiles are complete. Check bounds once there and per element only at the edges.
template <bool Full, typename Product>
inline void minimax_h3_store_int8(thread Product &c, device float *y,
                                  constant MinimaxH3Int8MM &p, uint m0, uint n0,
                                  threadgroup float *xst, threadgroup float *wst,
                                  threadgroup float *bst, MinimaxH3Residual residual) {
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint lr = at[0], lc = at[1];
      uint col = n0 + lc, row = m0 + lr;
      if (Full || (col < p.n && row < p.m)) {
        ulong dst = (ulong)row * p.ldy + col;
        float value = float(c[i]) * (xst[lr] * wst[lc]) + bst[lc];
        if (residual.scale) {
          uint base = residual.rows ? residual.rows[row] * residual.stride : 0u;
          y[dst] += residual.scale[base + col] * value;
        } else {
          y[dst] = value;
        }
      }
    }
}

// Apply row and column scales and optional FP32 bias to an INT8 product.
// Padded activations use 128-row blocks. A small tail can use a shorter
// product without changing the tile grid, row strides or accumulation order.
inline void minimax_h3_product(
    device const int8_t *w, device const float *ws, device const int8_t *xq,
    device const float *xs, device const float *bias, device float *y,
    constant MinimaxH3Int8MM &p, uint tg, uint t, MinimaxH3Residual residual,
    threadgroup float *xst, threadgroup float *wst, threadgroup float *bst) {
  constexpr uint BM = MINIMAX_H3_TILE_M, BN = MINIMAX_H3_TILE_N;
  uint padded_m = (p.m + BM - 1u) / BM * BM;
  uint tiles_m = padded_m / BM;
  uint tiles_n = (p.n + BN - 1u) / BN;
  uint group_tiles = tiles_m * MINIMAX_H3_MM_SWIZZLE_N;
  uint g = tg / group_tiles;
  uint rem = tg - g * group_tiles;
  uint gn0 = g * MINIMAX_H3_MM_SWIZZLE_N;
  uint gwidth = min(MINIMAX_H3_MM_SWIZZLE_N, tiles_n - gn0);
  uint tn = gn0 + (rem % gwidth);
  uint tm = rem / gwidth;
  uint m0 = tm * BM, n0 = tn * BN;

  // Stage per-row activation scales, per-column weight scales and optional
  // bias in threadgroup memory before the matrix multiply.
  xst[t] = (m0 + t < p.m) ? xs[m0 + t] : 0.0f;
  if (t < BN) {
    uint col = n0 + t;
    wst[t] = col < p.n ? ws[col] : 0.0f;
    bst[t] = (bias && p.has_bias && col < p.n) ? bias[col] : 0.0f;
  }

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tx(
      (device int8_t *)xq, dextents<int32_t, 2>(p.k, padded_m));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tw(
      (device int8_t *)w, dextents<int32_t, 2>(p.k, p.n));
  auto a = tx.slice(0, m0);
  auto b = tw.slice(0, n0);
  if (m0 + MINIMAX_H3_SHORT_ROWS >= p.m) {
    auto tail = minimax_h3_transposed_tile<MINIMAX_H3_SHORT_ROWS, int>(b, a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    minimax_h3_store_int8<false>(tail, y, p, m0, n0, xst, wst, bst, residual);
    return;
  }
  auto c = minimax_h3_transposed_tile<BM, int>(b, a);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (m0 + BM <= p.m && n0 + BN <= p.n)
    minimax_h3_store_int8<true>(c, y, p, m0, n0, xst, wst, bst, residual);
  else
    minimax_h3_store_int8<false>(c, y, p, m0, n0, xst, wst, bst, residual);
}

// Write the projected rows without a residual update.
kernel void minimax_h3_mm_int8(device const int8_t *w [[buffer(0)]],
                               device const float *ws [[buffer(1)]],
                               device const int8_t *xq [[buffer(2)]],
                               device const float *xs [[buffer(3)]],
                               device const float *bias [[buffer(4)]],
                               device float *y [[buffer(5)]],
                               constant MinimaxH3Int8MM &p [[buffer(6)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  threadgroup float xst[MINIMAX_H3_TILE_M];
  threadgroup float wst[MINIMAX_H3_TILE_N], bst[MINIMAX_H3_TILE_N];
  minimax_h3_product(w, ws, xq, xs, bias, y, p, tg, t,
                     {nullptr, nullptr, 0u}, xst, wst, bst);
}

// Add a biased video decoder projection with one scale per channel.
kernel void minimax_h3_mm_int8_scaled(device const int8_t *w [[buffer(0)]],
                                      device const float *ws [[buffer(1)]],
                                      device const int8_t *xq [[buffer(2)]],
                                      device const float *xs [[buffer(3)]],
                                      device const float *bias [[buffer(4)]],
                                      device float *y [[buffer(5)]],
                                      constant MinimaxH3Int8MM &p [[buffer(6)]],
                                      device const float *scale [[buffer(7)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint t [[thread_index_in_threadgroup]]) {
  threadgroup float xst[MINIMAX_H3_TILE_M];
  threadgroup float wst[MINIMAX_H3_TILE_N], bst[MINIMAX_H3_TILE_N];
  minimax_h3_product(w, ws, xq, xs, bias, y, p, tg, t,
                     {scale, nullptr, 0u}, xst, wst, bst);
}

// Add a denoiser projection using the modulation row of each token.
kernel void minimax_h3_mm_int8_gated(device const int8_t *w [[buffer(0)]],
                                     device const float *ws [[buffer(1)]],
                                     device const int8_t *xq [[buffer(2)]],
                                     device const float *xs [[buffer(3)]],
                                     device const float *scale [[buffer(4)]],
                                     device float *y [[buffer(5)]],
                                     constant MinimaxH3Int8MM &p [[buffer(6)]],
                                     device const uint *rows [[buffer(7)]],
                                     constant uint2 &gate [[buffer(8)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint t [[thread_index_in_threadgroup]]) {
  threadgroup float xst[MINIMAX_H3_TILE_M];
  threadgroup float wst[MINIMAX_H3_TILE_N], bst[MINIMAX_H3_TILE_N];
  minimax_h3_product(w, ws, xq, xs, nullptr, y, p, tg, t,
                     {scale + gate.y, rows, gate.x}, xst, wst, bst);
}

// INT8 row-scaled embedding lookup: row r of x gets token ids[r]'s row of table
// multiplied by scale[ids[r]], skipping rows whose id is negative.
kernel void minimax_h3_embed_int8(device const int8_t *table [[buffer(0)]],
                                  device const float *scale [[buffer(1)]],
                                  device const int *ids [[buffer(2)]],
                                  device float *x [[buffer(3)]],
                                  constant uint &dim [[buffer(4)]],
                                  uint2 i [[thread_position_in_grid]]) {
  int id = ids[i.y];
  if (id >= 0)
    x[i.y * dim + i.x] = float(table[uint(id) * dim + i.x]) * scale[uint(id)];
}

// Each pair of lanes normalizes one query row over the same 64 keys as the
// full-width softmax. Fewer query rows reduce the live accumulator count.
constant constexpr uint MINIMAX_H3_ATTN_GROUPS = 2,
                        MINIMAX_H3_QUERY_ROWS =
                            MINIMAX_H3_ATTN_GROUPS * FLASH_ATTN_64_ROWS_PER_SG;

// Full attention passes need only the active rows and padded head stride.
struct MinimaxH3Attend {
  uint rows, padded;
};

// Denoising can split the query tiles of every head across commands.
struct MinimaxH3AttentionSlice {
  uint rows, padded, tile_offset, slice_tiles;
};

// Expand an unsliced pass to cover all queries, including a partial last tile.
inline MinimaxH3AttentionSlice minimax_h3_full_attention(constant MinimaxH3Attend &p) {
  return {p.rows, p.padded, 0u,
          (p.rows + MINIMAX_H3_QUERY_ROWS - 1u) / MINIMAX_H3_QUERY_ROWS};
}

// Normalize a half row per lane. Preserve the order of the FP32 maximum,
// sum and output rescale across consecutive 64-key tiles.
template <bool Tail, uint D, typename T>
inline bool minimax_h3_softmax(threadgroup FlashAttn64Smem<T> &tile,
                               uint sg, uint lane, uint row, uint valid,
                               thread float &rmax, thread float &rsum) {
  constexpr uint Count = FLASH_ATTN_64_VECS;
  constexpr uint Width = FLASH_ATTN_64_VEC4;
  uint col = (lane & 1u) * FLASH_ATTN_64_HALF;
  uint base = row * FLASH_ATTN_64_TILE + col;
  threadgroup float4 *src = (threadgroup float4 *)(tile.scores + base);
  float4 v[Count], m4 = float4(-INFINITY);
  float scale = rsqrt(float(D)) * M_LOG2E_F;
  for (uint i = 0; i < Count; ++i) {
    v[i] = src[i] * scale;
    if constexpr (Tail) {
      uint4 keys = col + i * Width + uint4(0, 1, 2, 3);
      v[i] = select(v[i], float4(-INFINITY), keys >= valid);
    }
    m4 = max(m4, v[i]);
  }
  float bmax = max(max(m4.x, m4.y), max(m4.z, m4.w));
  bmax = max(bmax, simd_shuffle_xor(bmax, 1u));
  float new_max = max(rmax, bmax);
  float old_scale = (rmax == -INFINITY || new_max == -INFINITY)
                        ? 0.0f
                        : exp2(rmax - new_max);
  vec<T, Width> probs[Count];
  float4 s4 = float4(0.0f);
  for (uint i = 0; i < Count; ++i) {
    float4 e = exp2(v[i] - new_max);
    if constexpr (Tail) e = select(e, float4(0.0f), v[i] == float4(-INFINITY));
    probs[i] = vec<T, Width>(e);
    s4 += e;
  }
  float sum = (s4.x + s4.y) + (s4.z + s4.w);
  sum += simd_shuffle_xor(sum, 1u);
  rsum = rsum * old_scale + sum;
  rmax = new_max;
  bool changed = simd_any(old_scale != 1.0f);
  // Finish reading the scores before reusing their storage for probabilities.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup vec<T, Width> *dst = (threadgroup vec<T, Width> *)(tile.st.probs + base);
  for (uint i = 0; i < Count; ++i) dst[i] = probs[i];
  if ((lane & 1u) == 0u) tile.st.row_scale[row] = old_scale;
  if (lane == 0u) tile.st.sg_changed[sg] = changed;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return (tile.st.sg_changed[0] | tile.st.sg_changed[1]) != 0;
}

// Write scores directly to threadgroup memory. Only the last partial key
// tile needs a mask. Padded queries never contribute to a live row.
template <bool Tail, uint D, typename T, typename ScoreOp,
          typename OutputOp, typename Query, typename Tensor, typename Acc>
inline void minimax_h3_attention_tile(
    threadgroup FlashAttn64Smem<T> &tile,
    thread ScoreOp &sop, thread OutputOp &oop,
    thread Query &qt, thread Tensor &tk, thread Tensor &tv,
    thread Acc &acc, uint k0, uint valid, uint row,
    uint sg, uint lane, thread float &rmax, thread float &rsum) {
  using Shape = extents<int32_t, FLASH_ATTN_64_TILE, MINIMAX_H3_QUERY_ROWS>;
  tensor<threadgroup float, Shape, tensor_inline> scores(tile.scores, Shape());
  tensor<threadgroup T, Shape, tensor_inline> probs(tile.st.probs, Shape());
  auto kt = tk.slice(0, k0), vt = tv.slice(0, k0);
  sop.run(qt, kt, scores);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (minimax_h3_softmax<Tail, D>(tile, sg, lane, row, valid, rmax, rsum)) {
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
      if (acc.is_valid_element(i))
        acc[i] *= tile.st.row_scale[acc.get_multidimensional_index(i)[1]];
  }
  oop.run(probs, vt, acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// D includes any padding within a head. Only live channels set the softmax scale
// and the output stride within a row. Query and key tiles keep their own row counts.
template <typename T, uint D, uint Stride, uint Channels = D,
          bool Causal = false, uint Sharing = 1>
inline void minimax_h3_attention(
    device const T *qh, device const T *kh, device const T *vh, device float *o,
    MinimaxH3AttentionSlice p, uint tg, threadgroup FlashAttn64Smem<T> &tile,
    uint sg, uint lane) {
  constexpr uint Rows = MINIMAX_H3_QUERY_ROWS, BK = FLASH_ATTN_64_TILE;
  using Scope = execution_simdgroups<MINIMAX_H3_ATTN_GROUPS>;
  static_assert(Channels <= D && Sharing > 0, "head dimensions and grouping must fit");
  static_assert(MINIMAX_H3_ATTN_GROUPS == 2, "collect both rescale flags");
  uint rows = p.rows, padded = p.padded;
  uint h = tg / p.slice_tiles;
  uint q0 = (p.tile_offset + tg % p.slice_tiles) * Rows;
  if (q0 >= rows) return;
  constexpr auto sdesc =
      matmul2d_descriptor(Rows, BK, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto odesc =
      matmul2d_descriptor(Rows, D, BK, false, false, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<sdesc, Scope> sop;
  matmul2d<odesc, Scope> oop;
  ulong head_off = (ulong)h * padded * D;
  ulong kv_off = (ulong)(h / Sharing) * padded * D;
  using Size = dextents<int32_t, 2>;
  tensor<device T, Size, tensor_inline> tq((device T *)qh + head_off, Size(D, padded));
  tensor<device T, Size, tensor_inline> tk((device T *)kh + kv_off, Size(D, padded));
  tensor<device T, Size, tensor_inline> tv((device T *)vh + kv_off, Size(D, padded));
  using Prob = tensor<threadgroup T, extents<int32_t, BK, Rows>, tensor_inline>;
  auto qt = tq.slice(0, q0);
  auto acc = oop.template get_destination_cooperative_tensor<
      Prob, decltype(tv.slice(0, 0)), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  uint row = sg * FLASH_ATTN_64_ROWS_PER_SG + (lane >> 1u);
  float rmax = -INFINITY, rsum = 0.0f;
  // Full causal key tiles precede the query group. Its diagonal fits in one more tile.
  static_assert(BK % Rows == 0, "a query group cannot straddle two diagonal tiles");
  uint complete = Causal ? q0 : rows;
  uint k0 = 0;
  for (; k0 + BK <= complete; k0 += BK)
    minimax_h3_attention_tile<false, Channels>(
        tile, sop, oop, qt, tk, tv, acc, k0, BK, row, sg, lane, rmax, rsum);
  if (k0 < rows) {
    uint end = Causal ? min(rows, q0 + row + 1u) : rows;
    minimax_h3_attention_tile<true, Channels>(
        tile, sop, oop, qt, tk, tv, acc, k0, end - k0, row, sg, lane, rmax, rsum);
  }

  if ((lane & 1u) == 0u) tile.st.row_scale[row] = 1.0f / rsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) {
      auto at = acc.get_multidimensional_index(i);
      uint out_row = q0 + at[1];
      if (out_row < rows && (Channels == D || at[0] < Channels))
        o[(ulong)out_row * Stride + h * Channels + at[0]] = acc[i] * tile.st.row_scale[at[1]];
    }
}
