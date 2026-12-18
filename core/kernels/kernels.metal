// Kernels for DeepSeek-V4.1-Flash. Residual streams are BF16 in memory;
// other values the reference keeps in BF16 are rounded where it rounds them, and
// its activation quantization (FP8 E4M3, FP4 E2M1 with block scales) is
// applied exactly, so the GPU computes what inference/model.py computes.
// The shared number formats (fp8, fp4, bf16x4) are in formats.metal.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ---- number formats ----

inline float bf(float x) {  // round to BF16, ties to even
  uint u = as_type<uint>(x);
  return as_type<float>((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}
inline float pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline int exponent(float a) { return int((as_type<uint>(a) >> 23) & 0xFFu) - 127; }
inline float e8m0(uchar s) { return as_type<float>(uint(s) << 23); }
inline float e4m3(float v) {  // round |v| <= 448 to E4M3
  int e = max(exponent(fabs(v)), -6);
  return copysign(rint(fabs(v) * pow2(3 - e)) * pow2(e - 3), v);
}
inline float e2m1(float v) {  // round |v| <= 6 to E2M1
  int e = max(exponent(fabs(v)), 0);
  return copysign(rint(fabs(v) * pow2(1 - e)) * pow2(e - 1), v);
}
inline float pow2_scale(float amax, float inv_max) {  // kernel.py's fast_round_scale
  uint b = as_type<uint>(amax * inv_max);
  return pow2(int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) ? 1 : 0));
}
// FP8 activation quantization of one value; its block of 32 is the simdgroup.
inline float fp8_act(float v) {
  float s = pow2_scale(max(simd_max(fabs(v)), 1e-4f), 1.0f / 448.0f);
  return e4m3(clamp(v / s, -448.0f, 448.0f)) * s;
}
// The power-of-two scale of FP4 quantization per 32 (the indexer's): its
// block of 32 is the simdgroup.
inline float fp4_scale(float v) {
  return pow2_scale(max(simd_max(fabs(v)), 6.0f * 0x1p-126f), 1.0f / 6.0f);
}
inline float fp4_act(float v) {
  float s = fp4_scale(v);
  return e2m1(clamp(v / s, -6.0f, 6.0f)) * s;
}
// Four E4M3 codes to floats.
inline float4 fp8x4(uint u) {
  uint lo = ((u & 0x7Fu) << 7) | ((u & 0x80u) << 8) | ((u & 0x7F00u) << 15) | ((u & 0x8000u) << 16);
  uint hi = ((u & 0x7F0000u) >> 9) | ((u & 0x800000u) >> 8) | ((u & 0x7F000000u) >> 1) | (u & 0x80000000u);
  return float4(float2(as_type<half2>(lo)), float2(as_type<half2>(hi)));  // times 2^-8
}
// Eight E2M1 codes, low nibble first, to floats.
inline half2 e2m1x2(uint p) {
  return as_type<half2>(((p & 0x00070007u) << 9) | ((p & 0x00080008u) << 12));
}
inline void fp4x8_raw(uint u, thread float4 &a, thread float4 &b) {
  // Align two nibbles a half-word apart with the two halves of each pair.
  half2 p04 = e2m1x2(u), p15 = e2m1x2(u >> 4);
  half2 p26 = e2m1x2(u >> 8), p37 = e2m1x2(u >> 12);
  a = float4(p04.x, p15.x, p26.x, p37.x);
  b = float4(p04.y, p15.y, p26.y, p37.y);
}
inline void fp4x8(uint u, thread float4 &a, thread float4 &b) {
  fp4x8_raw(u, a, b);
  a *= 16384.0f;
  b *= 16384.0f;
}
// Four E2M1 codes, the low 16 bits of p, low nibble first, to floats.
inline float4 fp4x4(uint p) {
  half2 a = e2m1x2((p & 0xFu) | ((p & 0xF0u) << 12)), b = e2m1x2(((p >> 8) & 0xFu) | ((p & 0xF000u) << 4));
  return float4(float2(a), float2(b)) * 16384.0f;
}
// The E2M1 code of an E2M1 value: its sign bit, then its magnitude's place
// among 0, 0.5, 1, 1.5, 2, 3, 4 and 6.
inline uint e2m1_code(float v) {
  float a = fabs(v);
  uint m = a < 2.0f ? uint(a * 2.0f) : a < 4.0f ? 4u + uint(a >= 3.0f) : 6u + uint(a >= 6.0f);
  return m | (signbit(v) ? 8u : 0u);
}
// The E4M3 code of a value of E4M3 that is not negative, and its value.
inline uint e4m3_code(float v) {
  int e = exponent(v);
  return e < -6 ? uint(v * pow2(9)) : uint(e + 7) << 3 | (uint(v * pow2(3 - e)) & 7u);
}
inline float e4m3_value(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)))) * 256.0f;
}

// A state keeps its compressed rows and index keys as BF16, or packed as the
// reference quantizes them: a row's E2M1 codes, two to a byte with the even
// value in the low nibble, then its scales. A packed compressed row holds 512
// codes and an E4M3 scale for every 16 of them; a packed index key holds 128
// codes and an E8M0 scale, a power of two, for every 32. BF16 holds each value
// of either exactly.
#define COMP_ROW_BYTES 288
#define COMP_SCALES 256
#define KEY_ROW_BYTES 68
#define KEY_SCALES 64
// Values 4i to 4i + 3 of compressed row `row`: packed, or BF16 rows of 512
// values like the window's.
inline float4 comp_values(device const uchar *comp, uint row, uint i, uint packed) {
  if (!packed) return float4(((device const bfloat4 *)comp)[row * 128 + i]);
  device const uchar *r = comp + row * COMP_ROW_BYTES;
  return fp4x4(((device const ushort *)r)[i]) * e4m3_value(r[COMP_SCALES + i / 4]);
}
// Base byte pointer of compressed row `row` in either flat (`page_shift == 0`)
// or paged (`page_shift > 0`, `comp` holds device ulong page addresses) layout.
inline device const uchar *comp_row_ptr(device const uchar *comp, uint row, uint packed, ulong slice_off,
                                        uint page_shift) {
  ulong row_bytes = packed ? COMP_ROW_BYTES : 1024ul;
  if (page_shift) {
    device const ulong *addrs = (device const ulong *)comp;
    uint slot = row & ((1u << page_shift) - 1u);
    return (device const uchar *)(addrs[row >> page_shift] + slice_off) + (ulong)slot * row_bytes;
  }
  return comp + (ulong)row * row_bytes;
}
// Values 4i to 4i + 3 starting from resolved row byte pointer `r`.
inline float4 comp_row_values(device const uchar *r, uint i, uint packed) {
  if (!packed) return float4(((device const bfloat4 *)r)[i]);
  return fp4x4(((device const ushort *)r)[i]) * e4m3_value(r[COMP_SCALES + i / 4]);
}

// Sum over a threadgroup of up to 1024 threads; every thread gets the result.
inline float tg_sum(float v, threadgroup float *tmp, uint t, uint n) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t % 32 == 0) tmp[t / 32] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0;
  for (uint i = 0; i < (n + 31) / 32; i++) s += tmp[i];
  return s;
}
inline float tg_max(float v, threadgroup float *tmp, uint t, uint n) {
  v = simd_max(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t % 32 == 0) tmp[t / 32] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = -INFINITY;
  for (uint i = 0; i < (n + 31) / 32; i++) s = max(s, tmp[i]);
  return s;
}

// ---- matrix-vector products: one simdgroup per output row ----

struct MV {
  uint n, k;            // rows, columns
  uint group_rows;      // rows that read the same input slice (wo_a's groups)
  uint group_k;         // input offset between groups
  uint round;           // round results to BF16
  uint split;           // simdgroups sharing a row quad, each taking every split-th chunk
};

// A simdgroup computes 4 consecutive rows over every split-th 16-byte chunk
// (lane-interleaved), so that each input chunk a lane loads serves four
// weight rows; the split partial sums meet in threadgroup memory.
// 8 simdgroups per threadgroup, i.e. 32 / split rows. The forms of N = 3
// (*_3) run up to 3 products of one k and split on the same input in one
// dispatch (grid y), each with its rows and output stride (buffer 11), the
// second's weights, scales and outputs at buffers 5 to 7, the third's at 8 to
// 10; a product with fewer threadgroups than the grid's width skips the rest.
inline void mv_store(float4 acc, threadgroup float4 *part, device float *y, constant MV &p, uint n,
                     uint row, uint sg, uint lane) {
  acc = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
  if (p.split > 1) {
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % p.split) return;
    for (uint i = 1; i < p.split; i++) acc += part[sg + i];
  }
  if (lane < 4 && row < n) y[row + lane] = p.round ? bf(acc[lane]) : acc[lane];
}

// Decode the even and odd E4M3 bytes in parallel, scaled by 2^-8.
inline float4 ds_fp8_pairs(uint u) {
  // Each 16-bit lane holds the same byte position from the two half-words.
  half2 ac = as_type<half2>(((u & 0x007F007Fu) << 7) | ((u & 0x00800080u) << 8));
  half2 bd = as_type<half2>(((u & 0x7F007F00u) >> 1) | (u & 0x80008000u));
  return float4(ac.x, bd.x, ac.y, bd.y);  // times 2^-8
}

// FP8 E4M3 weights with one UE8M0 scale per 32 x 32 block.
template <uint N>
kernel void mv_fp8(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                   device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                   constant MV &p [[buffer(4)]], device const uchar *w1 [[buffer(5)]],
                   device const uchar *s1 [[buffer(6)]], device float *y1 [[buffer(7)]],
                   device const uchar *w2 [[buffer(8)]], device const uchar *s2 [[buffer(9)]],
                   device float *y2 [[buffer(10)]], constant uint2 *rows [[buffer(11)]],
                   uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[8];
  if (N > 1 && g.y) w = g.y == 1 ? w1 : w2, s = g.y == 1 ? s1 : s2, y = g.y == 1 ? y1 : y2;
  uint tg = g.x, n = N > 1 ? rows[g.y].x : p.n;
  uint row = (tg * (8 / p.split) + sg / p.split) * 4, chunks = p.k / 16;
  float4 acc = 0;
  if (row < n) {
    device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.k);
    device const uchar *sr = s + (row / 32) * (p.k / 32);
    device const float4 *xr = (device const float4 *)(x + (row / p.group_rows) * p.group_k);
    for (uint c = (sg % p.split) * 32 + lane; c < chunks; c += 32 * p.split) {
      uint4 q[4];  // the weights first: their loads go out before the inputs' and the scale's
      for (uint r = 0; r < 4; r++) q[r] = wr[r * chunks + c];
      float sc = e8m0(sr[c / 2]) * 256.0f;
      float4 x0 = xr[4 * c], x1 = xr[4 * c + 1], x2 = xr[4 * c + 2], x3 = xr[4 * c + 3];
      for (uint r = 0; r < 4; r++) {
        float4 d = ds_fp8_pairs(q[r].x) * x0 + ds_fp8_pairs(q[r].y) * x1 + ds_fp8_pairs(q[r].z) * x2 + ds_fp8_pairs(q[r].w) * x3;
        acc[r] += (d.x + d.y + d.z + d.w) * sc;
      }
    }
  }
  mv_store(acc, part, y, p, n, row, sg, lane);
}

// BF16 weights.
template <uint N>
kernel void mv_bf16(device const ushort *w [[buffer(0)]], device const float *x [[buffer(2)]],
                    device float *y [[buffer(3)]], constant MV &p [[buffer(4)]],
                    device const ushort *w1 [[buffer(5)]], device float *y1 [[buffer(7)]],
                    device const ushort *w2 [[buffer(8)]], device float *y2 [[buffer(10)]],
                    constant uint2 *rows [[buffer(11)]], uint2 g [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[8];
  if (N > 1 && g.y) w = g.y == 1 ? w1 : w2, y = g.y == 1 ? y1 : y2;
  uint tg = g.x, n = N > 1 ? rows[g.y].x : p.n;
  uint row = (tg * (8 / p.split) + sg / p.split) * 4, chunks = p.k / 8;
  float4 acc = 0;
  if (row < n) {
    device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.k);
    device const float4 *xr = (device const float4 *)x;
    for (uint c = (sg % p.split) * 32 + lane; c < chunks; c += 32 * p.split) {
      uint4 q[4];  // weights first so their loads issue ahead of the input vector
#pragma unroll
      for (uint r = 0; r < 4; r++) q[r] = wr[r * chunks + c];
      float4 x0 = xr[2 * c], x1 = xr[2 * c + 1];
#pragma unroll
      for (uint r = 0; r < 4; r++) {
        float4 d = bf16x4(q[r].xy) * x0 + bf16x4(q[r].zw) * x1;
        acc[r] += d.x + d.y + d.z + d.w;
      }
    }
  }
  mv_store(acc, part, y, p, n, row, sg, lane);
}

// The same products for m of up to 8 input rows (stride lda floats; outputs
// at stride ldy): each weight chunk a lane loads serves every row, and each
// row's sums are those mv_fp8 and mv_bf16 make for it alone.
struct MVM { MV mv; uint m, lda, ldy; };

// Reduces and stores one batch row j from a register accumulator without
// dynamic array indexing so the compiler keeps all row accumulators in registers.
inline void mvm_reduce_row(thread float4 &a, uint j, threadgroup float4 (*part)[8],
                           uint split, uint sg, uint lane) {
  a = float4(simd_sum(a.x), simd_sum(a.y), simd_sum(a.z), simd_sum(a.w));
  if (split > 1u && lane == 0u) part[j][sg] = a;
}

inline void mvm_emit_row(float4 a, uint j, threadgroup float4 (*part)[8],
                         device float *y, constant MVM &p, uint n, uint ldy,
                         uint row, uint sg, uint lane) {
  if (p.mv.split > 1u) {
    for (uint i = 1u; i < p.mv.split; i++) a += part[j][sg + i];
  }
  if (lane < 4u && row < n)
    y[(ulong)j * ldy + row + lane] = p.mv.round ? bf(a[lane]) : a[lane];
}

template <uint N>
kernel void mvm_fp8(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                    device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                    constant MVM &p [[buffer(4)]], device const uchar *w1 [[buffer(5)]],
                    device const uchar *s1 [[buffer(6)]], device float *y1 [[buffer(7)]],
                    device const uchar *w2 [[buffer(8)]], device const uchar *s2 [[buffer(9)]],
                    device float *y2 [[buffer(10)]], constant uint2 *rows [[buffer(11)]],
                    uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[4][8];
  if (N > 1 && g.y) w = g.y == 1 ? w1 : w2, s = g.y == 1 ? s1 : s2, y = g.y == 1 ? y1 : y2;
  uint tg = g.x, n = N > 1 ? rows[g.y].x : p.mv.n, ldy = N > 1 ? rows[g.y].y : p.ldy;
  uint row = (tg * (8 / p.mv.split) + sg / p.mv.split) * 4, chunks = p.mv.k / 16;
  uint c_start = (sg % p.mv.split) * 32 + lane;
  uint c_step = 32 * p.mv.split;
  device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.mv.k);
  device const uchar *sr = s + (row / 32) * (p.mv.k / 32);
  x += (row / p.mv.group_rows) * p.mv.group_k;

#define MVM_FP8_ROW_ACC(xr_ptr, av)                                                             \
  {                                                                                             \
    float4 d = w0 * (xr_ptr)[4u * c] + w1v * (xr_ptr)[4u * c + 1u] +                            \
               w2v * (xr_ptr)[4u * c + 2u] + w3v * (xr_ptr)[4u * c + 3u];                       \
    av[r] += (d.x + d.y + d.z + d.w) * sc;                                                      \
  }

  if (p.m <= 2u) {
    float4 a0 = 0, a1 = 0;
    if (row < n) {
      device const float4 *xr0 = (device const float4 *)x;
      device const float4 *xr1 = (device const float4 *)(x + p.lda);
      for (uint c = c_start; c < chunks; c += c_step) {
        uint4 q[4];
#pragma unroll
        for (uint r = 0; r < 4; r++) q[r] = wr[r * chunks + c];
        float sc = e8m0(sr[c / 2]) * 256.0f;
        float4 x00 = xr0[4u * c], x01 = xr0[4u * c + 1u], x02 = xr0[4u * c + 2u], x03 = xr0[4u * c + 3u];
        float4 x10 = 0, x11 = 0, x12 = 0, x13 = 0;
        if (p.m > 1u) {
          x10 = xr1[4u * c], x11 = xr1[4u * c + 1u], x12 = xr1[4u * c + 2u], x13 = xr1[4u * c + 3u];
        }
#pragma unroll
        for (uint r = 0; r < 4; r++) {
          float4 w0 = ds_fp8_pairs(q[r].x), w1v = ds_fp8_pairs(q[r].y), w2v = ds_fp8_pairs(q[r].z), w3v = ds_fp8_pairs(q[r].w);
          float4 d0 = w0 * x00 + w1v * x01 + w2v * x02 + w3v * x03;
          a0[r] += (d0.x + d0.y + d0.z + d0.w) * sc;
          if (p.m > 1u) {
            float4 d1 = w0 * x10 + w1v * x11 + w2v * x12 + w3v * x13;
            a1[r] += (d1.x + d1.y + d1.z + d1.w) * sc;
          }
        }
      }
    }
    mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
    if (p.m > 1u) mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
    if (p.mv.split > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg % p.mv.split) return;
    }
    mvm_emit_row(a0, 0u, part, y, p, n, ldy, row, sg, lane);
    if (p.m > 1u) mvm_emit_row(a1, 1u, part, y, p, n, ldy, row, sg, lane);
    return;
  }

  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  if (row < n) {
    device const float4 *xr0 = (device const float4 *)x;
    device const float4 *xr1 = (device const float4 *)(x + p.lda);
    device const float4 *xr2 = (device const float4 *)(x + 2ul * p.lda);
    device const float4 *xr3 = (device const float4 *)(x + 3ul * p.lda);
    for (uint c = c_start; c < chunks; c += c_step) {
      uint4 q[4];
#pragma unroll
      for (uint r = 0; r < 4; r++) q[r] = wr[r * chunks + c];
      float sc = e8m0(sr[c / 2]) * 256.0f;
#pragma unroll
      for (uint r = 0; r < 4; r++) {
        float4 w0 = ds_fp8_pairs(q[r].x), w1v = ds_fp8_pairs(q[r].y), w2v = ds_fp8_pairs(q[r].z), w3v = ds_fp8_pairs(q[r].w);
        MVM_FP8_ROW_ACC(xr0, a0);
        MVM_FP8_ROW_ACC(xr1, a1);
        MVM_FP8_ROW_ACC(xr2, a2);
        if (p.m > 3u) MVM_FP8_ROW_ACC(xr3, a3);
      }
    }
  }
  mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a2, 2u, part, p.mv.split, sg, lane);
  if (p.m > 3u) mvm_reduce_row(a3, 3u, part, p.mv.split, sg, lane);
  if (p.mv.split > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % p.mv.split) return;
  }
  mvm_emit_row(a0, 0u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row(a1, 1u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row(a2, 2u, part, y, p, n, ldy, row, sg, lane);
  if (p.m > 3u) mvm_emit_row(a3, 3u, part, y, p, n, ldy, row, sg, lane);
#undef MVM_FP8_ROW_ACC
}

inline void mvm_reduce_row2(thread float2 &a, uint j, threadgroup float2 (*part)[8],
                            uint split, uint sg, uint lane) {
  a = float2(simd_sum(a.x), simd_sum(a.y));
  if (split > 1u && lane == 0u) part[j][sg] = a;
}

inline void mvm_emit_row2(float2 a, uint j, threadgroup float2 (*part)[8],
                          device float *y, constant MVM &p, uint n, uint ldy,
                          uint row, uint sg, uint lane) {
  if (p.mv.split > 1u) {
    for (uint i = 1u; i < p.mv.split; i++) a += part[j][sg + i];
  }
  if (lane < 2u && row < n)
    y[(ulong)j * ldy + row + lane] = p.mv.round ? bf(a[lane]) : a[lane];
}

// FP8 multi-row kernel for 5..8 batch rows: 2 output rows per simdgroup keeps
// all 8 accumulators and decoded weights inside the register budget without spilling.
template <uint N>
kernel void mvm_fp8_8(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                      device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                      constant MVM &p [[buffer(4)]], device const uchar *w1 [[buffer(5)]],
                      device const uchar *s1 [[buffer(6)]], device float *y1 [[buffer(7)]],
                      device const uchar *w2 [[buffer(8)]], device const uchar *s2 [[buffer(9)]],
                      device float *y2 [[buffer(10)]], constant uint2 *rows [[buffer(11)]],
                      uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[8][8];
  if (N > 1 && g.y) w = g.y == 1 ? w1 : w2, s = g.y == 1 ? s1 : s2, y = g.y == 1 ? y1 : y2;
  uint tg = g.x, n = N > 1 ? rows[g.y].x : p.mv.n, ldy = N > 1 ? rows[g.y].y : p.ldy;
  uint row = (tg * (8 / p.mv.split) + sg / p.mv.split) * 2, chunks = p.mv.k / 16;
  uint c_start = (sg % p.mv.split) * 32 + lane;
  uint c_step = 32 * p.mv.split;
  float2 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  if (row < n) {
    device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.mv.k);
    device const uchar *sr = s + (row / 32) * (p.mv.k / 32);
    x += (row / p.mv.group_rows) * p.mv.group_k;
    device const float4 *xr0 = (device const float4 *)x;
    device const float4 *xr1 = (device const float4 *)(x + p.lda);
    device const float4 *xr2 = (device const float4 *)(x + 2ul * p.lda);
    device const float4 *xr3 = (device const float4 *)(x + 3ul * p.lda);
    device const float4 *xr4 = (device const float4 *)(x + 4ul * p.lda);
    device const float4 *xr5 = (device const float4 *)(x + 5ul * p.lda);
    device const float4 *xr6 = (device const float4 *)(x + 6ul * p.lda);
    device const float4 *xr7 = (device const float4 *)(x + 7ul * p.lda);
    for (uint c = c_start; c < chunks; c += c_step) {
      uint4 q0 = wr[c], q1 = wr[chunks + c];
      float sc = e8m0(sr[c / 2]) * 256.0f;
      float4 w00 = ds_fp8_pairs(q0.x), w01 = ds_fp8_pairs(q0.y), w02 = ds_fp8_pairs(q0.z), w03 = ds_fp8_pairs(q0.w);
      float4 w10 = ds_fp8_pairs(q1.x), w11 = ds_fp8_pairs(q1.y), w12 = ds_fp8_pairs(q1.z), w13 = ds_fp8_pairs(q1.w);
#define MVM_FP8_2R(xr_ptr, av)                                                                  \
  {                                                                                             \
    float4 x0 = (xr_ptr)[4u * c], x1 = (xr_ptr)[4u * c + 1u],                                   \
           x2 = (xr_ptr)[4u * c + 2u], x3 = (xr_ptr)[4u * c + 3u];                              \
    float4 d0 = w00 * x0 + w01 * x1 + w02 * x2 + w03 * x3;                                      \
    float4 d1 = w10 * x0 + w11 * x1 + w12 * x2 + w13 * x3;                                      \
    (av).x += (d0.x + d0.y + d0.z + d0.w) * sc;                                                 \
    (av).y += (d1.x + d1.y + d1.z + d1.w) * sc;                                                 \
  }
      MVM_FP8_2R(xr0, a0);
      MVM_FP8_2R(xr1, a1);
      MVM_FP8_2R(xr2, a2);
      MVM_FP8_2R(xr3, a3);
      MVM_FP8_2R(xr4, a4);
      if (p.m > 5u) MVM_FP8_2R(xr5, a5);
      if (p.m > 6u) MVM_FP8_2R(xr6, a6);
      if (p.m > 7u) MVM_FP8_2R(xr7, a7);
#undef MVM_FP8_2R
    }
  }
  mvm_reduce_row2(a0, 0u, part, p.mv.split, sg, lane);
  mvm_reduce_row2(a1, 1u, part, p.mv.split, sg, lane);
  mvm_reduce_row2(a2, 2u, part, p.mv.split, sg, lane);
  mvm_reduce_row2(a3, 3u, part, p.mv.split, sg, lane);
  mvm_reduce_row2(a4, 4u, part, p.mv.split, sg, lane);
  if (p.m > 5u) mvm_reduce_row2(a5, 5u, part, p.mv.split, sg, lane);
  if (p.m > 6u) mvm_reduce_row2(a6, 6u, part, p.mv.split, sg, lane);
  if (p.m > 7u) mvm_reduce_row2(a7, 7u, part, p.mv.split, sg, lane);
  if (p.mv.split > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % p.mv.split) return;
  }
  mvm_emit_row2(a0, 0u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row2(a1, 1u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row2(a2, 2u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row2(a3, 3u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row2(a4, 4u, part, y, p, n, ldy, row, sg, lane);
  if (p.m > 5u) mvm_emit_row2(a5, 5u, part, y, p, n, ldy, row, sg, lane);
  if (p.m > 6u) mvm_emit_row2(a6, 6u, part, y, p, n, ldy, row, sg, lane);
  if (p.m > 7u) mvm_emit_row2(a7, 7u, part, y, p, n, ldy, row, sg, lane);
}

template <uint N>
kernel void mvm_bf16(device const ushort *w [[buffer(0)]], device const float *x [[buffer(2)]],
                     device float *y [[buffer(3)]], constant MVM &p [[buffer(4)]],
                     device const ushort *w1 [[buffer(5)]], device float *y1 [[buffer(7)]],
                     device const ushort *w2 [[buffer(8)]], device float *y2 [[buffer(10)]],
                     constant uint2 *rows [[buffer(11)]], uint2 g [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[8][8];
  if (N > 1 && g.y) w = g.y == 1 ? w1 : w2, y = g.y == 1 ? y1 : y2;
  uint tg = g.x, n = N > 1 ? rows[g.y].x : p.mv.n, ldy = N > 1 ? rows[g.y].y : p.ldy;
  uint row = (tg * (8 / p.mv.split) + sg / p.mv.split) * 4, chunks = p.mv.k / 8;
  uint c_start = (sg % p.mv.split) * 32 + lane;
  uint c_step = 32 * p.mv.split;
  device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.mv.k);

#define MVM_BF16_DOT(j, av)                                                             \
  {                                                                                     \
    device const float4 *xr = (device const float4 *)(x + (ulong)(j) * p.lda);          \
    float4 d = w0 * xr[2u * c] + w1v * xr[2u * c + 1u];                                 \
    av[r] += d.x + d.y + d.z + d.w;                                                     \
  }

  if (p.m <= 2u) {
    float4 a0 = 0, a1 = 0;
    if (row < n) {
      for (uint c = c_start; c < chunks; c += c_step) {
        uint4 q[4];
#pragma unroll
        for (uint r = 0; r < 4; r++) q[r] = wr[r * chunks + c];
        device const float4 *xr0 = (device const float4 *)x;
        float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
        float4 x10 = 0, x11 = 0;
        if (p.m > 1u) {
          device const float4 *xr1 = (device const float4 *)(x + p.lda);
          x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
        }
#pragma unroll
        for (uint r = 0; r < 4; r++) {
          float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
          float4 d0 = w0 * x00 + w1v * x01;
          a0[r] += d0.x + d0.y + d0.z + d0.w;
          if (p.m > 1u) {
            float4 d1 = w0 * x10 + w1v * x11;
            a1[r] += d1.x + d1.y + d1.z + d1.w;
          }
        }
      }
    }
    mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
    if (p.m > 1u) mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
    if (p.mv.split > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg % p.mv.split) return;
    }
    mvm_emit_row(a0, 0u, part, y, p, n, ldy, row, sg, lane);
    if (p.m > 1u) mvm_emit_row(a1, 1u, part, y, p, n, ldy, row, sg, lane);
    return;
  }

  if (p.m <= 4u) {
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (row < n) {
      device const float4 *xr0 = (device const float4 *)x;
      device const float4 *xr1 = (device const float4 *)(x + p.lda);
      device const float4 *xr2 = (device const float4 *)(x + 2ul * p.lda);
      device const float4 *xr3 = (device const float4 *)(x + 3ul * p.lda);
      for (uint c = c_start; c < chunks; c += c_step) {
        uint4 q[4];
#pragma unroll
        for (uint r = 0; r < 4; r++) q[r] = wr[r * chunks + c];
        float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
        float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
        float4 x20 = xr2[2u * c], x21 = xr2[2u * c + 1u];
        float4 x30 = (p.m > 3u) ? xr3[2u * c] : float4(0);
        float4 x31 = (p.m > 3u) ? xr3[2u * c + 1u] : float4(0);
#pragma unroll
        for (uint r = 0; r < 4; r++) {
          float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
          float4 d0 = w0 * x00 + w1v * x01;
          a0[r] += d0.x + d0.y + d0.z + d0.w;
          float4 d1 = w0 * x10 + w1v * x11;
          a1[r] += d1.x + d1.y + d1.z + d1.w;
          float4 d2 = w0 * x20 + w1v * x21;
          a2[r] += d2.x + d2.y + d2.z + d2.w;
          if (p.m > 3u) {
            float4 d3 = w0 * x30 + w1v * x31;
            a3[r] += d3.x + d3.y + d3.z + d3.w;
          }
        }
      }
    }
    mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
    mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
    mvm_reduce_row(a2, 2u, part, p.mv.split, sg, lane);
    if (p.m > 3u) mvm_reduce_row(a3, 3u, part, p.mv.split, sg, lane);
    if (p.mv.split > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg % p.mv.split) return;
    }
    mvm_emit_row(a0, 0u, part, y, p, n, ldy, row, sg, lane);
    mvm_emit_row(a1, 1u, part, y, p, n, ldy, row, sg, lane);
    mvm_emit_row(a2, 2u, part, y, p, n, ldy, row, sg, lane);
    if (p.m > 3u) mvm_emit_row(a3, 3u, part, y, p, n, ldy, row, sg, lane);
    return;
  }

  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  if (row < n) {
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
  mvm_emit_row(a0, 0u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row(a1, 1u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row(a2, 2u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row(a3, 3u, part, y, p, n, ldy, row, sg, lane);
  mvm_emit_row(a4, 4u, part, y, p, n, ldy, row, sg, lane);
  if (p.m > 5u) mvm_emit_row(a5, 5u, part, y, p, n, ldy, row, sg, lane);
  if (p.m > 6u) mvm_emit_row(a6, 6u, part, y, p, n, ldy, row, sg, lane);
  if (p.m > 7u) mvm_emit_row(a7, 7u, part, y, p, n, ldy, row, sg, lane);
#undef MVM_BF16_DOT
}

#define MV_KERNELS(k)                                              \
  typedef decltype(k<1>) k##_t;                                    \
  template [[host_name(#k)]] kernel k##_t k<1>;                    \
  template [[host_name(#k "_2")]] kernel k##_t k<2>;               \
  template [[host_name(#k "_3")]] kernel k##_t k<3>;
MV_KERNELS(mv_fp8)
MV_KERNELS(mv_bf16)
MV_KERNELS(mvm_fp8)
MV_KERNELS(mvm_fp8_8)
MV_KERNELS(mvm_bf16)

// Expands one DIM-wide projection value into four hyper-connection residual streams.
inline void hc_post_write(float v0, uint d, device const float *mix,
                          device const bfloat *res, device bfloat *out) {
  float r0 = res[d];
  float r1 = res[5120u + d];
  float r2 = res[10240u + d];
  float r3 = res[15360u + d];
  for (uint k = 0; k < 4u; k++) {
    float v = mix[4u + k] * v0;
    v += mix[8u + k] * r0;
    v += mix[12u + k] * r1;
    v += mix[16u + k] * r2;
    v += mix[20u + k] * r3;
    out[k * 5120u + d] = bfloat(bf(v));
  }
}

// Single-row FP8 matrix-vector product with fused hyper-connection stream expansion.
kernel void mv_fp8_hc_post(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                           device const float *x [[buffer(2)]], device const float *mix [[buffer(3)]],
                           constant MV &p [[buffer(4)]], device const bfloat *res [[buffer(5)]],
                           device bfloat *out [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[8];
  uint row = (tg * (8u / p.split) + sg / p.split) * 4u, chunks = p.k / 16u;
  float4 acc = 0;
  if (row < p.n) {
    device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.k);
    device const uchar *sr = s + (row / 32u) * (p.k / 32u);
    device const float4 *xr = (device const float4 *)x;
    for (uint c = (sg % p.split) * 32u + lane; c < chunks; c += 32u * p.split) {
      uint4 q[4];
      for (uint r = 0; r < 4u; r++) q[r] = wr[r * chunks + c];
      float sc = e8m0(sr[c / 2u]) * 256.0f;
      float4 x0 = xr[4u * c], x1 = xr[4u * c + 1u], x2 = xr[4u * c + 2u], x3 = xr[4u * c + 3u];
      for (uint r = 0; r < 4u; r++) {
        float4 d = ds_fp8_pairs(q[r].x) * x0 + ds_fp8_pairs(q[r].y) * x1 + ds_fp8_pairs(q[r].z) * x2 + ds_fp8_pairs(q[r].w) * x3;
        acc[r] += (d.x + d.y + d.z + d.w) * sc;
      }
    }
  }
  acc = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
  if (p.split > 1u) {
    if (lane == 0u) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % p.split) return;
    for (uint i = 1u; i < p.split; i++) acc += part[sg + i];
  }
  if (lane < 4u && row < p.n) {
    float v0 = p.round ? bf(acc[lane]) : acc[lane];
    hc_post_write(v0, row + lane, mix, res, out);
  }
}

// Finishes reduction for one batch row and expands it into four residual streams.
inline void mvm_emit_hc_post(float4 a, uint j, threadgroup float4 (*part)[8],
                             device const float *mix, device const bfloat *res,
                             device bfloat *out, constant MVM &p, uint row,
                             uint sg, uint lane) {
  if (p.mv.split > 1u) {
    for (uint i = 1u; i < p.mv.split; i++) a += part[j][sg + i];
  }
  if (lane < 4u && row < p.mv.n) {
    float v0 = p.mv.round ? bf(a[lane]) : a[lane];
    hc_post_write(v0, row + lane, mix + (ulong)j * 24u,
                  res + (ulong)j * 20480u, out + (ulong)j * 20480u);
  }
}

// Two-row FP8 matrix-vector product with fused hyper-connection stream expansion.
kernel void mvm_fp8_hc_post(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                            device const float *x [[buffer(2)]], device const float *mix [[buffer(3)]],
                            constant MVM &p [[buffer(4)]], device const bfloat *res [[buffer(5)]],
                            device bfloat *out [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[2][8];
  uint row = (tg * (8u / p.mv.split) + sg / p.mv.split) * 4u, chunks = p.mv.k / 16u;
  uint c_start = (sg % p.mv.split) * 32u + lane;
  uint c_step = 32u * p.mv.split;
  float4 a0 = 0, a1 = 0;
  if (row < p.mv.n) {
    device const uint4 *wr = (device const uint4 *)(w + (ulong)row * p.mv.k);
    device const uchar *sr = s + (row / 32u) * (p.mv.k / 32u);
    device const float4 *xr0 = (device const float4 *)x;
    device const float4 *xr1 = (device const float4 *)(x + p.lda);
    for (uint c = c_start; c < chunks; c += c_step) {
      uint4 q[4];
#pragma unroll
      for (uint r = 0; r < 4u; r++) q[r] = wr[r * chunks + c];
      float sc = e8m0(sr[c / 2u]) * 256.0f;
      float4 x00 = xr0[4u * c], x01 = xr0[4u * c + 1u], x02 = xr0[4u * c + 2u], x03 = xr0[4u * c + 3u];
      float4 x10 = xr1[4u * c], x11 = xr1[4u * c + 1u], x12 = xr1[4u * c + 2u], x13 = xr1[4u * c + 3u];
#pragma unroll
      for (uint r = 0; r < 4u; r++) {
        float4 w0 = ds_fp8_pairs(q[r].x), w1v = ds_fp8_pairs(q[r].y), w2v = ds_fp8_pairs(q[r].z), w3v = ds_fp8_pairs(q[r].w);
        float4 d0 = w0 * x00 + w1v * x01 + w2v * x02 + w3v * x03;
        a0[r] += (d0.x + d0.y + d0.z + d0.w) * sc;
        float4 d1 = w0 * x10 + w1v * x11 + w2v * x12 + w3v * x13;
        a1[r] += (d1.x + d1.y + d1.z + d1.w) * sc;
      }
    }
  }
  mvm_reduce_row(a0, 0u, part, p.mv.split, sg, lane);
  mvm_reduce_row(a1, 1u, part, p.mv.split, sg, lane);
  if (p.mv.split > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg % p.mv.split) return;
  }
  mvm_emit_hc_post(a0, 0u, part, mix, res, out, p, row, sg, lane);
  mvm_emit_hc_post(a1, 1u, part, mix, res, out, p, row, sg, lane);
}

// Decode a selected expert's exact E8M0 scale bytes, once per expert per layer.
// Each group restores one 4096-byte tile. Dense outlier tiles retain the original bytes.
kernel void expand_expert_scales(device const uint *bank [[buffer(0)]],
                                 device uint4 *dst [[buffer(1)]],
                                 device const int *routes [[buffer(2)]],
                                 constant uint2 &args [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint tile_words = 130, tiles = 270, experts = 384, picks = 6, row_len = 16;
  uint e = tg.y;
  if (args.y * picks < experts) {
    e = routes[(tg.y / picks) * row_len + tg.y % picks];
    for (uint prev = 0; prev < tg.y / picks; ++prev) {
      for (uint k = 0; k < picks; ++k) {
        if (uint(routes[prev * row_len + k]) == e) return;
      }
    }
  }
  device const uint *tile = bank + ((args.x * experts + e) * tiles + tg.x) * tile_words;
  device uint4 *out = dst + (e * tiles + tg.x) * 256;
  uint count = tile[1];
  device const uint *extra = bank + tile[0];
  if (count == 1024) {
    out[tid] = uint4(extra[tid * 4], extra[tid * 4 + 1], extra[tid * 4 + 2], extra[tid * 4 + 3]);
    return;
  }
  uint bits = (tile[2 + tid / 2] >> (16 * (tid & 1))) & 65535;
  uint4 rows = (uint4(bits) >> uint4(0, 4, 8, 12)) & 15u;
  uint4 scales = ((rows * 0x00204081u) & 0x01010101u) | 0x78787878u;
  // Keep patches in group memory so each lane stores one final vector.
  threadgroup uint4 local_plane[256];
  if (count) {
    local_plane[tid] = scales;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < count; j += 256) {
      uint item = extra[j];
      ((threadgroup uchar *)local_plane)[item >> 8] = uchar(item);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    scales = local_plane[tid];
  }
  out[tid] = scales;
}

// ---- routed experts: MXFP4 codes and scales in cache slots ----

// p: an MXFP4 expert's codes (w1, w2, w3 back to back) and scales; or the
// GGUF rows of w1, w3 and w2 (see gguf.metal).
struct Expert { device const uchar *p[3]; float weight; float pad; };

// One tile of up to 4 (row, slot) pairs sharing a routed expert.
struct ExpertGroup {
  device const uchar *p[3];
  uint count;
  uint pad;
  ushort row[4];
  ushort slot[4];
  float weight[4];
};

// Cached resident GPU addresses for one routed expert of a layer.
struct LayerExpertAddr {
  ulong p[3];
  ulong pad;
};

// Parameters for GPU-side resident expert group packing.
struct ResolveParams {
  uint m, topk, num_experts, up_x, down_x, copy_rt, grp_div;
};

// One 32-value chunk c of 4 FP4 rows (row stride `stride` bytes, scale
// stride stride / 16) against the chunk's inputs xv, added to acc.
inline void fp4_chunk4(device const uchar *w, device const uchar *s, uint stride, thread const float4 *xv,
                       uint c, thread float4 &acc) {
  uint sstride = stride / 16;
  for (uint r = 0; r < 4; r++) {
    uint4 q = ((device const uint4 *)(w + r * stride))[c];
    float4 a, b, d = 0;
    fp4x8_raw(q.x, a, b); d += a * xv[0] + b * xv[1];
    fp4x8_raw(q.y, a, b); d += a * xv[2] + b * xv[3];
    fp4x8_raw(q.z, a, b); d += a * xv[4] + b * xv[5];
    fp4x8_raw(q.w, a, b); d += a * xv[6] + b * xv[7];
    acc[r] += ((d.x + d.y + d.z + d.w) * 16384.0f) * e8m0(s[r * sstride + c]);
  }
}

// Dot products of 4 FP4 rows with one input; lane-partial sums.
inline float4 fp4_dot4(device const uchar *w, device const uchar *s, uint stride,
                       device const float4 *x, uint chunks, uint lane) {
  float4 acc = 0;
  for (uint c = lane; c < chunks; c += 32) {
    float4 xv[8];
    for (uint i = 0; i < 8; i++) xv[i] = x[8 * c + i];
    fp4_chunk4(w, s, stride, xv, c, acc);
  }
  return acc;
}

// h[e][r] = weight_e * silu(min(w1 x, 10)) * clamp(w3 x, -10, 10) for expert
// e, quantized to FP8 per 32 rows: a threadgroup's rows. A simdgroup
// computes 4 rows of both w1 and w3, loading each input chunk once.
kernel void moe_up(constant Expert *ex [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *h [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float block[32];
  if (!ex[tg.y].p[0]) return;  // a null entry: no expert
  uint row = (tg.x * 8 + sg) * 4, e = tg.y;
  constexpr uint K = 5120, W = K / 2 * 2304, S = K / 32 * 2304;
  device const uchar *w = ex[e].p[0] + row * (K / 2), *s = ex[e].p[1] + row * (K / 32);
  device const float4 *xv = (device const float4 *)x;
  float4 a = 0, b = 0;
  for (uint c = lane; c < K / 32; c += 32) {
    float4 xc[8];
    for (uint i = 0; i < 8; i++) xc[i] = xv[8 * c + i];
    fp4_chunk4(w, s, K / 2, xc, c, a);
    fp4_chunk4(w + 2 * W, s + 2 * S, K / 2, xc, c, b);
  }
  a = float4(simd_sum(a.x), simd_sum(a.y), simd_sum(a.z), simd_sum(a.w));
  b = float4(simd_sum(b.x), simd_sum(b.y), simd_sum(b.z), simd_sum(b.w));
  if (lane < 4) {
    float g = min(bf(a[lane]), 10.0f), u = clamp(bf(b[lane]), -10.0f, 10.0f);
    block[sg * 4 + lane] = bf(g / (1.0f + exp(-g)) * u * ex[e].weight);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) h[e * 2304 + tg.x * 32 + lane] = fp8_act(block[lane]);
}

// y[d] = bf16(sum_e bf16(w2_e h_e) + shared[d]), then the hyper-connection
// expansion of y into the four streams (hc_post). A threadgroup takes 4 rows,
// simdgroup e expert e; the experts' parts are summed in expert order. With
// pm, each expert with an entry writes its part to parts instead.
kernel void moe_down(constant Expert *ex [[buffer(0)]], device const float *h [[buffer(1)]],
                     device const float *shared_out [[buffer(2)]], device const float *mix [[buffer(3)]],
                     device const bfloat *res [[buffer(4)]], device bfloat *out [[buffer(5)]],
                     constant uint &n [[buffer(6)]], constant uint &pm [[buffer(7)]], device float *parts [[buffer(8)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[8];
  if (!pm && !ex[0].p[0]) return;  // null entries: no expert
  if (pm && !ex[sg].p[0]) return;
  uint d = tg * 4;
  constexpr uint K = 2304, W = 5120 * 2304 / 2, S = 5120 * 2304 / 32;
  device const uchar *w2 = ex[sg].p[0] + W + d * (K / 2);
  device const uchar *s2 = ex[sg].p[1] + S + d * (K / 32);
  device const float4 *hv = (device const float4 *)(h + sg * K);
  float4 a = 0;
  for (uint c = lane; c < 64u; c += 32u) {
    float4 xv[8];
    for (uint i = 0; i < 8; i++) xv[i] = hv[8 * c + i];
    fp4_chunk4(w2, s2, K / 2, xv, c, a);
  }
  uint c_tail = 64u + (lane & 7u), r_tail = lane >> 3;
  uint4 qt = ((device const uint4 *)(w2 + r_tail * (K / 2)))[c_tail];
  uchar st = s2[r_tail * (K / 32) + c_tail];
  float4 ta, tb, td = 0;
  fp4x8_raw(qt.x, ta, tb); td += ta * hv[8 * c_tail + 0] + tb * hv[8 * c_tail + 1];
  fp4x8_raw(qt.y, ta, tb); td += ta * hv[8 * c_tail + 2] + tb * hv[8 * c_tail + 3];
  fp4x8_raw(qt.z, ta, tb); td += ta * hv[8 * c_tail + 4] + tb * hv[8 * c_tail + 5];
  fp4x8_raw(qt.w, ta, tb); td += ta * hv[8 * c_tail + 6] + tb * hv[8 * c_tail + 7];
  float tail_sum = ((td.x + td.y + td.z + td.w) * 16384.0f) * e8m0(st);
#pragma unroll
  for (uint r = 0; r < 4; r++) {
    float o = simd_shuffle(tail_sum, 8u * r + (lane & 7u));
    if (lane < 8u) a[r] += o;
  }
  a = float4(bf(simd_sum(a.x)), bf(simd_sum(a.y)), bf(simd_sum(a.z)), bf(simd_sum(a.w)));
  if (pm) {
    if (lane == 0)
      for (uint r = 0; r < 4; r++) parts[(d + r) * 8 + sg] = a[r];
    return;
  }
  if (lane == 0) part[sg] = a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < 4) {
    uint i = d + lane;
    float y = 0;
    for (uint e = 0; e < n; e++) y += part[e][lane];
    float v0 = bf(y + shared_out[i]);
    for (uint k = 0; k < 4; k++) {
      float v = mix[4 + k] * v0;
      for (uint j = 0; j < 4; j++) v += mix[8 + 4 * j + k] * res[j * 5120 + i];
      out[k * 5120 + i] = bfloat(bf(v));
    }
  }
}

// Compile-time specialized helper for CNT (2..4) pairs sharing one 32-value FP4
// chunk of 4 weight rows without runtime count branches.
template <uint CNT>
inline void fp4_chunk4_g(device const uchar *w, device const uchar *s, uint stride,
                         uint c,
                         device const float4 *x0, device const float4 *x1,
                         device const float4 *x2, device const float4 *x3,
                         thread float4 &a0, thread float4 &a1, thread float4 &a2, thread float4 &a3) {
  uint sstride = stride / 16, base = 8u * c;
#pragma unroll
  for (uint r = 0; r < 4; r++) {
    uint4 q = ((device const uint4 *)(w + r * stride))[c];
    float s_row = e8m0(s[r * sstride + c]);
    float4 d0 = 0, d1 = 0, d2 = 0, d3 = 0, wa, wb;
    fp4x8_raw(q.x, wa, wb);
    d0 += wa * x0[base + 0] + wb * x0[base + 1];
    d1 += wa * x1[base + 0] + wb * x1[base + 1];
    if (CNT > 2u) d2 += wa * x2[base + 0] + wb * x2[base + 1];
    if (CNT > 3u) d3 += wa * x3[base + 0] + wb * x3[base + 1];
    fp4x8_raw(q.y, wa, wb);
    d0 += wa * x0[base + 2] + wb * x0[base + 3];
    d1 += wa * x1[base + 2] + wb * x1[base + 3];
    if (CNT > 2u) d2 += wa * x2[base + 2] + wb * x2[base + 3];
    if (CNT > 3u) d3 += wa * x3[base + 2] + wb * x3[base + 3];
    fp4x8_raw(q.z, wa, wb);
    d0 += wa * x0[base + 4] + wb * x0[base + 5];
    d1 += wa * x1[base + 4] + wb * x1[base + 5];
    if (CNT > 2u) d2 += wa * x2[base + 4] + wb * x2[base + 5];
    if (CNT > 3u) d3 += wa * x3[base + 4] + wb * x3[base + 5];
    fp4x8_raw(q.w, wa, wb);
    d0 += wa * x0[base + 6] + wb * x0[base + 7];
    d1 += wa * x1[base + 6] + wb * x1[base + 7];
    if (CNT > 2u) d2 += wa * x2[base + 6] + wb * x2[base + 7];
    if (CNT > 3u) d3 += wa * x3[base + 6] + wb * x3[base + 7];
    a0[r] += ((d0.x + d0.y + d0.z + d0.w) * 16384.0f) * s_row;
    a1[r] += ((d1.x + d1.y + d1.z + d1.w) * 16384.0f) * s_row;
    if (CNT > 2u) a2[r] += ((d2.x + d2.y + d2.z + d2.w) * 16384.0f) * s_row;
    if (CNT > 3u) a3[r] += ((d3.x + d3.y + d3.z + d3.w) * 16384.0f) * s_row;
  }
}

// Specialized helper computing CNT (2..4) grouped MXFP4 up projections.
template <uint CNT>
inline void moe_up_g_cnt(device const uchar *w1, device const uchar *s1,
                         device const uchar *w3, device const uchar *s3,
                         ExpertGroup eg, device const float *x, device float *h,
                         uint topk, uint tg_x, uint sg, uint lane,
                         threadgroup float (&block)[4][32]) {
  constexpr uint K = 5120;
  device const float4 *x0 = (device const float4 *)(x + (ulong)eg.row[0] * K);
  device const float4 *x1 = (device const float4 *)(x + (ulong)eg.row[1] * K);
  device const float4 *x2 = CNT > 2u ? (device const float4 *)(x + (ulong)eg.row[2] * K) : x0;
  device const float4 *x3 = CNT > 3u ? (device const float4 *)(x + (ulong)eg.row[3] * K) : x0;
  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  float4 b0 = 0, b1 = 0, b2 = 0, b3 = 0;
  for (uint c = lane; c < K / 32; c += 32) {
    fp4_chunk4_g<CNT>(w1, s1, K / 2, c, x0, x1, x2, x3, a0, a1, a2, a3);
    fp4_chunk4_g<CNT>(w3, s3, K / 2, c, x0, x1, x2, x3, b0, b1, b2, b3);
  }
#define MOE_UP_G_STORE(j, av, bv)                                                          \
  {                                                                                        \
    float4 ar = float4(simd_sum(av.x), simd_sum(av.y), simd_sum(av.z), simd_sum(av.w));    \
    float4 br = float4(simd_sum(bv.x), simd_sum(bv.y), simd_sum(bv.z), simd_sum(bv.w));    \
    if (lane < 4u) {                                                                       \
      float g = min(bf(ar[lane]), 10.0f), u = clamp(bf(br[lane]), -10.0f, 10.0f);          \
      block[j][sg * 4 + lane] = bf(g / (1.0f + exp(-g)) * u * eg.weight[j]);               \
    }                                                                                      \
  }
  MOE_UP_G_STORE(0, a0, b0);
  MOE_UP_G_STORE(1, a1, b1);
  if (CNT > 2u) MOE_UP_G_STORE(2, a2, b2);
  if (CNT > 3u) MOE_UP_G_STORE(3, a3, b3);
#undef MOE_UP_G_STORE
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < CNT) {
    ulong pair = (ulong)eg.row[sg] * topk + eg.slot[sg];
    h[pair * 2304 + tg_x * 32 + lane] = fp8_act(block[sg][lane]);
  }
}

// Expert-grouped MXFP4 up projection for m >= 2 small batches, bit-exact with moe_up.
kernel void moe_up_g(device const ExpertGroup *groups [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *h [[buffer(2)]], constant uint &topk [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float block[4][32];
  ExpertGroup eg = groups[tg.y];
  uint cnt = eg.count;
  if (!cnt || !eg.p[0]) return;
  uint row = (tg.x * 8 + sg) * 4;
  constexpr uint K = 5120, W = K / 2 * 2304, S = K / 32 * 2304;
  device const uchar *w1 = eg.p[0] + row * (K / 2), *s1 = eg.p[1] + row * (K / 32);
  device const uchar *w3 = w1 + 2 * W, *s3 = s1 + 2 * S;
  if (cnt == 1u) {
    device const float4 *x0 = (device const float4 *)(x + (ulong)eg.row[0] * K);
    float4 a0 = 0, b0 = 0;
    for (uint c = lane; c < K / 32; c += 32) {
      float4 xc[8];
      for (uint i = 0; i < 8; i++) xc[i] = x0[8u * c + i];
      fp4_chunk4(w1, s1, K / 2, xc, c, a0);
      fp4_chunk4(w3, s3, K / 2, xc, c, b0);
    }
    a0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));
    b0 = float4(simd_sum(b0.x), simd_sum(b0.y), simd_sum(b0.z), simd_sum(b0.w));
    if (lane < 4u) {
      float g = min(bf(a0[lane]), 10.0f), u = clamp(bf(b0[lane]), -10.0f, 10.0f);
      block[0][sg * 4 + lane] = bf(g / (1.0f + exp(-g)) * u * eg.weight[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      ulong pair = (ulong)eg.row[0] * topk + eg.slot[0];
      h[pair * 2304 + tg.x * 32 + lane] = fp8_act(block[0][lane]);
    }
  } else if (cnt == 2u) {
    moe_up_g_cnt<2u>(w1, s1, w3, s3, eg, x, h, topk, tg.x, sg, lane, block);
  } else if (cnt == 3u) {
    moe_up_g_cnt<3u>(w1, s1, w3, s3, eg, x, h, topk, tg.x, sg, lane, block);
  } else {
    moe_up_g_cnt<4u>(w1, s1, w3, s3, eg, x, h, topk, tg.x, sg, lane, block);
  }
}

// Specialized helper computing CNT (2..4) grouped MXFP4 down projections.
template <uint CNT>
inline void moe_down_g_cnt(device const uchar *w2, device const uchar *s2,
                           ExpertGroup eg, device const float *h, device float *parts,
                           uint topk, uint d, uint lane) {
  constexpr uint K = 2304;
  device const float4 *h0 = (device const float4 *)(h + ((ulong)eg.row[0] * topk + eg.slot[0]) * K);
  device const float4 *h1 = (device const float4 *)(h + ((ulong)eg.row[1] * topk + eg.slot[1]) * K);
  device const float4 *h2 = CNT > 2u ? (device const float4 *)(h + ((ulong)eg.row[2] * topk + eg.slot[2]) * K) : h0;
  device const float4 *h3 = CNT > 3u ? (device const float4 *)(h + ((ulong)eg.row[3] * topk + eg.slot[3]) * K) : h0;
  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (uint c = lane; c < 64u; c += 32u)
    fp4_chunk4_g<CNT>(w2, s2, K / 2, c, h0, h1, h2, h3, a0, a1, a2, a3);
  uint c_tail = 64u + (lane & 7u), r_tail = lane >> 3, base = 8u * c_tail;
  uint4 qt = ((device const uint4 *)(w2 + r_tail * (K / 2)))[c_tail];
  uchar st = s2[r_tail * (K / 32) + c_tail];
  float4 d0 = 0, d1 = 0, d2 = 0, d3 = 0, wa, wb;
  fp4x8_raw(qt.x, wa, wb);
  d0 += wa * h0[base + 0] + wb * h0[base + 1];
  d1 += wa * h1[base + 0] + wb * h1[base + 1];
  if (CNT > 2u) d2 += wa * h2[base + 0] + wb * h2[base + 1];
  if (CNT > 3u) d3 += wa * h3[base + 0] + wb * h3[base + 1];
  fp4x8_raw(qt.y, wa, wb);
  d0 += wa * h0[base + 2] + wb * h0[base + 3];
  d1 += wa * h1[base + 2] + wb * h1[base + 3];
  if (CNT > 2u) d2 += wa * h2[base + 2] + wb * h2[base + 3];
  if (CNT > 3u) d3 += wa * h3[base + 2] + wb * h3[base + 3];
  fp4x8_raw(qt.z, wa, wb);
  d0 += wa * h0[base + 4] + wb * h0[base + 5];
  d1 += wa * h1[base + 4] + wb * h1[base + 5];
  if (CNT > 2u) d2 += wa * h2[base + 4] + wb * h2[base + 5];
  if (CNT > 3u) d3 += wa * h3[base + 4] + wb * h3[base + 5];
  fp4x8_raw(qt.w, wa, wb);
  d0 += wa * h0[base + 6] + wb * h0[base + 7];
  d1 += wa * h1[base + 6] + wb * h1[base + 7];
  if (CNT > 2u) d2 += wa * h2[base + 6] + wb * h2[base + 7];
  if (CNT > 3u) d3 += wa * h3[base + 6] + wb * h3[base + 7];
  float s_row = e8m0(st);
  float t0 = ((d0.x + d0.y + d0.z + d0.w) * 16384.0f) * s_row;
  float t1 = ((d1.x + d1.y + d1.z + d1.w) * 16384.0f) * s_row;
  float t2 = CNT > 2u ? ((d2.x + d2.y + d2.z + d2.w) * 16384.0f) * s_row : 0;
  float t3 = CNT > 3u ? ((d3.x + d3.y + d3.z + d3.w) * 16384.0f) * s_row : 0;
#pragma unroll
  for (uint r = 0; r < 4; r++) {
    uint src_lane = 8u * r + (lane & 7u);
    float o0 = simd_shuffle(t0, src_lane);
    float o1 = simd_shuffle(t1, src_lane);
    float o2 = CNT > 2u ? simd_shuffle(t2, src_lane) : 0;
    float o3 = CNT > 3u ? simd_shuffle(t3, src_lane) : 0;
    if (lane < 8u) {
      a0[r] += o0;
      a1[r] += o1;
      if (CNT > 2u) a2[r] += o2;
      if (CNT > 3u) a3[r] += o3;
    }
  }
#define MOE_DOWN_G_STORE(j, av)                                                                          \
  {                                                                                                      \
    float4 ar = float4(bf(simd_sum(av.x)), bf(simd_sum(av.y)), bf(simd_sum(av.z)), bf(simd_sum(av.w)));  \
    if (lane == 0u) {                                                                                    \
      ulong base_p = ((ulong)eg.row[j] * 5120 + d) * 8 + eg.slot[j];                                     \
      for (uint r = 0; r < 4; r++) parts[base_p + r * 8] = ar[r];                                        \
    }                                                                                                    \
  }
  MOE_DOWN_G_STORE(0, a0);
  MOE_DOWN_G_STORE(1, a1);
  if (CNT > 2u) MOE_DOWN_G_STORE(2, a2);
  if (CNT > 3u) MOE_DOWN_G_STORE(3, a3);
#undef MOE_DOWN_G_STORE
}

// Expert-grouped MXFP4 down projection writing per-(row, slot) parts for moe_parts_m.
kernel void moe_down_g(device const ExpertGroup *groups [[buffer(0)]], device const float *h [[buffer(1)]],
                       device float *parts [[buffer(2)]], constant uint &topk [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  ExpertGroup eg = groups[tg.y];
  uint cnt = eg.count;
  if (!cnt || !eg.p[0]) return;
  uint d = (tg.x * 8 + sg) * 4;
  constexpr uint K = 2304, W = 5120 * 2304 / 2, S = 5120 * 2304 / 32;
  device const uchar *w2 = eg.p[0] + W + d * (K / 2);
  device const uchar *s2 = eg.p[1] + S + d * (K / 32);
  if (cnt == 1u) {
    device const float4 *h0 = (device const float4 *)(h + ((ulong)eg.row[0] * topk + eg.slot[0]) * K);
    float4 a0 = 0;
    for (uint c = lane; c < 64u; c += 32u) {
      float4 xv[8];
      for (uint i = 0; i < 8; i++) xv[i] = h0[8u * c + i];
      fp4_chunk4(w2, s2, K / 2, xv, c, a0);
    }
    uint c_tail = 64u + (lane & 7u), r_tail = lane >> 3, base = 8u * c_tail;
    uint4 qt = ((device const uint4 *)(w2 + r_tail * (K / 2)))[c_tail];
    uchar st = s2[r_tail * (K / 32) + c_tail];
    float4 d0 = 0, wa, wb;
    fp4x8_raw(qt.x, wa, wb); d0 += wa * h0[base + 0] + wb * h0[base + 1];
    fp4x8_raw(qt.y, wa, wb); d0 += wa * h0[base + 2] + wb * h0[base + 3];
    fp4x8_raw(qt.z, wa, wb); d0 += wa * h0[base + 4] + wb * h0[base + 5];
    fp4x8_raw(qt.w, wa, wb); d0 += wa * h0[base + 6] + wb * h0[base + 7];
    float t0 = ((d0.x + d0.y + d0.z + d0.w) * 16384.0f) * e8m0(st);
#pragma unroll
    for (uint r = 0; r < 4; r++) {
      float o0 = simd_shuffle(t0, 8u * r + (lane & 7u));
      if (lane < 8u) a0[r] += o0;
    }
    float4 ar = float4(bf(simd_sum(a0.x)), bf(simd_sum(a0.y)), bf(simd_sum(a0.z)), bf(simd_sum(a0.w)));
    if (lane == 0u) {
      ulong base_p = ((ulong)eg.row[0] * 5120 + d) * 8 + eg.slot[0];
      for (uint r = 0; r < 4; r++) parts[base_p + r * 8] = ar[r];
    }
  } else if (cnt == 2u) {
    moe_down_g_cnt<2u>(w2, s2, eg, h, parts, topk, d, lane);
  } else if (cnt == 3u) {
    moe_down_g_cnt<3u>(w2, s2, eg, h, parts, topk, d, lane);
  } else {
    moe_down_g_cnt<4u>(w2, s2, eg, h, parts, topk, d, lane);
  }
}

// Batched reduction of m rows' expert parts in ascending expert-ID order,
// bit-exact with moe_parts per row.
kernel void moe_parts_m(device const float *parts [[buffer(0)]], device const float *shared_out [[buffer(1)]],
                        device const float *mix [[buffer(2)]], device const bfloat *res [[buffer(3)]],
                        device bfloat *out [[buffer(4)]], constant uint &n [[buffer(5)]],
                        uint2 gi [[thread_position_in_grid]]) {
  uint i = gi.x, row = gi.y;
  device const float *rp = parts + (ulong)row * 5120 * 8;
  device const float *rm = mix + (ulong)row * 24;
  device const bfloat *rr = res + (ulong)row * 20480;
  device bfloat *ro = out + (ulong)row * 20480;
  float y = 0;
  for (uint e = 0; e < n; e++) y += rp[i * 8 + e];
  float v0 = bf(y + shared_out[(ulong)row * 5120 + i]);
  for (uint k = 0; k < 4; k++) {
    float v = rm[4 + k] * v0;
    for (uint j = 0; j < 4; j++) v += rm[8 + 4 * j + k] * rr[j * 5120 + i];
    ro[k * 5120 + i] = bfloat(bf(v));
  }
}

// GPU-side resident expert table resolver for one decoded row: sorts topk
// routed experts in ascending expert-ID order and copies RT for host stats.
kernel void resolve_experts_row(device const int *rt [[buffer(0)]],
                                device const LayerExpertAddr *addrs [[buffer(1)]],
                                device Expert *out [[buffer(2)]],
                                device int *rt_copy [[buffer(3)]],
                                constant uint &topk [[buffer(4)]],
                                uint t [[thread_index_in_threadgroup]]) {
  if (t < 16u) rt_copy[t] = rt[t];
  if (t != 0u) return;
  int idx[8];
  float wts[8];
  for (uint k = 0; k < topk; k++) {
    idx[k] = rt[k];
    wts[k] = as_type<float>(rt[8 + k]);
  }
  for (uint i = 1; i < topk; i++)
    for (uint j = i; j > 0 && idx[j - 1] > idx[j]; j--) {
      int ti = idx[j]; idx[j] = idx[j - 1]; idx[j - 1] = ti;
      float tw = wts[j]; wts[j] = wts[j - 1]; wts[j - 1] = tw;
    }
  for (uint k = 0; k < topk; k++) {
    LayerExpertAddr a = addrs[idx[k]];
    out[k].p[0] = (device const uchar *)a.p[0];
    out[k].p[1] = (device const uchar *)a.p[1];
    out[k].p[2] = (device const uchar *)a.p[2];
    out[k].weight = wts[k];
    out[k].pad = 0;
  }
}

// GPU-side resident expert group packer for m <= 16 rows: preserves each row's
// ascending expert-ID slot order, groups pairs by expert in tiles of up to 4,
// and writes indirect dispatch arguments for up_g and down_g.
kernel void resolve_expert_groups(device const int *rt [[buffer(0)]],
                                  device const LayerExpertAddr *addrs [[buffer(1)]],
                                  device ExpertGroup *out [[buffer(2)]],
                                  device uint *indirect [[buffer(3)]],
                                  device int *rt_copy [[buffer(4)]],
                                  constant ResolveParams &rp [[buffer(5)]],
                                  uint t [[thread_index_in_threadgroup]]) {
  if (rp.copy_rt) {
    uint words = rp.m * 16u;
    for (uint i = t; i < words; i += 32u) rt_copy[i] = rt[i];
  }
  if (t != 0u) return;
  uint pair_key[96];
  float pair_w[96];
  uint np = 0;
  for (uint r = 0; r < rp.m; r++) {
    int idx[8];
    float wts[8];
    for (uint k = 0; k < rp.topk; k++) {
      idx[k] = rt[r * 16 + k];
      wts[k] = as_type<float>(rt[r * 16 + 8 + k]);
    }
    for (uint i = 1; i < rp.topk; i++)
      for (uint j = i; j > 0 && idx[j - 1] > idx[j]; j--) {
        int ti = idx[j]; idx[j] = idx[j - 1]; idx[j - 1] = ti;
        float tw = wts[j]; wts[j] = wts[j - 1]; wts[j - 1] = tw;
      }
    for (uint k = 0; k < rp.topk; k++) {
      pair_key[np] = (uint(idx[k]) << 12) | (r << 4) | k;
      pair_w[np] = wts[k];
      np++;
    }
  }
  for (uint i = 1; i < np; i++) {
    uint key = pair_key[i];
    float w = pair_w[i];
    uint j = i;
    while (j > 0 && pair_key[j - 1] > key) {
      pair_key[j] = pair_key[j - 1];
      pair_w[j] = pair_w[j - 1];
      j--;
    }
    pair_key[j] = key;
    pair_w[j] = w;
  }
  uint ng = 0, i = 0;
  while (i < np) {
    uint e = pair_key[i] >> 12;
    LayerExpertAddr a = addrs[e];
    uint c = 0;
    ExpertGroup g = {};
    g.p[0] = (device const uchar *)a.p[0];
    g.p[1] = (device const uchar *)a.p[1];
    g.p[2] = (device const uchar *)a.p[2];
    while (i < np && (pair_key[i] >> 12) == e && c < 4u) {
      uint key = pair_key[i];
      g.row[c] = ushort((key >> 4) & 0xFFu);
      g.slot[c] = ushort(key & 0xFu);
      g.weight[c] = pair_w[i];
      c++;
      i++;
    }
    g.count = c;
    out[ng++] = g;
  }
  uint div = rp.grp_div ? rp.grp_div : 1u;
  uint ng_y = (ng + div - 1u) / div;
  uint ng_pad = ng_y * div;
  ExpertGroup zero_g = {};
  for (uint z = ng; z < ng_pad; z++) out[z] = zero_g;
  indirect[0] = rp.up_x;
  indirect[1] = ng_y;
  indirect[2] = 1u;
  indirect[3] = rp.down_x;
  indirect[4] = ng_y;
  indirect[5] = 1u;
}

// A decoded row's routed experts from their parts (moe_down and gg_down with
// pm: row i's part of expert e at parts[8 i + e]), summed and expanded into
// the four streams exactly as those kernels do it.
kernel void moe_parts(device const float *parts [[buffer(0)]], device const float *shared_out [[buffer(1)]],
                      device const float *mix [[buffer(2)]], device const bfloat *res [[buffer(3)]],
                      device bfloat *out [[buffer(4)]], constant uint &n [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
  float y = 0;
  for (uint e = 0; e < n; e++) y += parts[i * 8 + e];
  float v0 = bf(y + shared_out[i]);
  for (uint k = 0; k < 4; k++) {
    float v = mix[4 + k] * v0;
    for (uint j = 0; j < 4; j++) v += mix[8 + 4 * j + k] * res[j * 5120 + i];
    out[k * 5120 + i] = bfloat(bf(v));
  }
}

// ---- elementwise and normalization ----

// Rows of 512 values of positions [first, first + count) between buffers whose
// row for position p is (p - base) % mod: FP32 rows (the compressor's,
// copy_rows) or BF16 rows (keys, copy_keys).
struct Copy { uint first, count, src_base, src_mod, dst_base, dst_mod; };
template <typename T>
kernel void copy_rows(device const T *src [[buffer(0)]], device T *dst [[buffer(1)]],
                      constant Copy &c [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
  uint p = c.first + g.y, i = g.x * 256 + t;
  dst[((p - c.dst_base) % c.dst_mod) * 512 + i] = src[((p - c.src_base) % c.src_mod) * 512 + i];
}
template [[host_name("copy_rows")]] kernel void copy_rows<float>(device const float *, device float *, constant Copy &, uint2, uint);
template [[host_name("copy_keys")]] kernel void copy_rows<ushort>(device const ushort *, device ushort *, constant Copy &, uint2, uint);

kernel void act_quant(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
  y[i] = fp8_act(x[i]);
}

// Rows of the embedding table (BF16, staged per token) into the four streams.
kernel void embed(device const ushort *row [[buffer(0)]], device bfloat *h [[buffer(1)]],
                  uint2 i [[thread_position_in_grid]]) {
  float v = as_type<float>(uint(row[i.y * 5120 + i.x]) << 16);
  for (uint c = 0; c < 4; c++) h[i.y * 20480 + c * 5120 + i.x] = bfloat(v);
}

// Kernels that work on token rows take the row from the last grid dimension.

// RMSNorm of n values with weights, rounded to BF16; q gets its FP8
// activation quantization. One threadgroup of 1024 threads per row; n % 1024
// == 0 or n <= 1024 with n % 32 == 0.
kernel void rmsnorm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                    device float *y [[buffer(2)]], device float *q [[buffer(3)]],
                    constant uint &n [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float tmp[32];
  x += row * n, y += row * n, q += row * n;
  float ss = 0;
  for (uint i = t; i < n; i += nt) ss += x[i] * x[i];
  float r = rsqrt(tg_sum(ss, tmp, t, nt) / n + 1e-20f);
  for (uint i = t; i < n; i += nt) {
    float v = bf(w[i] * (x[i] * r));
    y[i] = v;
    q[i] = fp8_act(v);
  }
}

// Hyper-connection mixes, part 1: 24 dot products with the flattened four
// streams and their sum of squares, split over 16 threadgroups of 256.
kernel void hc_mix(device const float *fn [[buffer(0)]], device const bfloat *x [[buffer(1)]],
                   device float *part [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                   uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[25][8];
  uint tg = g.x;
  x += g.y * 20480, part += g.y * 400;
  float acc[25] = {0};
  for (uint i = tg * 1280 + t; i < tg * 1280 + 1280; i += 256) {
    float v = x[i];
    acc[24] += v * v;
    for (uint j = 0; j < 24; j++) acc[j] += fn[j * 20480 + i] * v;
  }
  for (uint j = 0; j < 25; j++) {
    float v = simd_sum(acc[j]);
    if (t % 32 == 0) tmp[j][t / 32] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 25) {
    float v = 0;
    for (uint i = 0; i < 8; i++) v += tmp[t][i];
    part[tg * 25 + t] = v;
  }
}

// Part 2: pre (4), post (4) and the Sinkhorn-normalized comb (4 x 4), in
// one simdgroup: lane j * 4 + k holds comb[j][k]. Row and column sums add in
// index order, as the reference does.
inline float row_sum(float c, uint t) {
  uint b = t & 12u;
  return simd_shuffle(c, b) + simd_shuffle(c, b + 1) + simd_shuffle(c, b + 2) + simd_shuffle(c, b + 3);
}
inline float col_sum(float c, uint t) {
  uint b = t & 3u;
  return simd_shuffle(c, b) + simd_shuffle(c, b + 4) + simd_shuffle(c, b + 8) + simd_shuffle(c, b + 12);
}
inline void hc_split(device const float *part, device const float *scale, device const float *base,
                     device float *mix, uint t) {
  float m = 0;
  if (t < 25)
    for (uint i = 0; i < 16; i++) m += part[i * 25 + t];
  float r = rsqrt(simd_shuffle(m, 24) / 20480 + 1e-20f), v = m * r;
  if (t < 4) mix[t] = 1.0f / (1.0f + exp(-(v * scale[0] + base[t]))) + 1e-6f;
  else if (t < 8) mix[t] = 2.0f / (1.0f + exp(-(v * scale[1] + base[t])));
  uint i = t & 15u;
  float c = simd_shuffle(v, 8 + i) * scale[2] + base[8 + i];
  uint b = t & 12u;
  float mx = max(max(simd_shuffle(c, b), simd_shuffle(c, b + 1)), max(simd_shuffle(c, b + 2), simd_shuffle(c, b + 3)));
  c = exp(c - mx);
  c = c / row_sum(c, t) + 1e-6f;
  c = c / (col_sum(c, t) + 1e-6f);
  for (uint it = 1; it < 20; it++) {
    c = c / (row_sum(c, t) + 1e-6f);
    c = c / (col_sum(c, t) + 1e-6f);
  }
  if (t < 16) mix[8 + t] = c;
}

// The residual part of a decoded row's FFN input, known before attention:
// with the attention's mix (pre a, post p, comb C), the FFN input is
// sum_k a_k (p_k A + sum_j C_jk x_j) for attention output A, so its residual
// part is sum_j (sum_k a_k C_jk) x_j. Writes it RMS-normalized times the
// FFN norm weight w. 1024 threads.
inline void residual(device const bfloat *x, device const float *mix, device const float *w, device float *y,
                     threadgroup float *tmp, uint t) {
  float c[4], v[5], ss = 0;
  for (uint j = 0; j < 4; j++)
    c[j] = mix[0] * mix[8 + 4 * j] + mix[1] * mix[9 + 4 * j] + mix[2] * mix[10 + 4 * j] + mix[3] * mix[11 + 4 * j];
  for (uint i = 0; i < 5; i++) {
    uint d = t + 1024 * i;
    v[i] = c[0] * x[d] + c[1] * x[5120 + d] + c[2] * x[10240 + d] + c[3] * x[15360 + d];
    ss += v[i] * v[i];
  }
  float r = rsqrt(tg_sum(ss, tmp, t, 1024) / 5120 + 1e-20f);
  for (uint i = 0; i < 5; i++) y[t + 1024 * i] = w[t + 1024 * i] * v[i] * r;
}

// hc_pre then RMSNorm: y = norm(bf16(sum_c pre[c] x[c])), q = its FP8 quantization.
// With a grid of (rows, 2), threadgroup (r, 1) runs part 2 for row r beside
// it: from part 1's sums at buffer 5, scale and base into the mixes at 8;
// then, if res, the residual part of the row's FFN input from x and these
// mixes, with the norm weights at 9, into buffer 10.
kernel void hc_pre_norm(device const bfloat *x [[buffer(0)]], device const float *mix [[buffer(1)]],
                        device const float *w [[buffer(2)]], device float *y [[buffer(3)]],
                        device float *q [[buffer(4)]], device const float *part [[buffer(5)]],
                        device const float *scale [[buffer(6)]], device const float *base [[buffer(7)]],
                        device float *mixes [[buffer(8)]], device const float *rw [[buffer(9)]],
                        device float *ry [[buffer(10)]], constant uint &res [[buffer(11)]],
                        uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  uint row = g.x;
  x += row * 20480;
  if (g.y) {
    if (t < 32) hc_split(part + row * 400, scale, base, mixes + row * 24, t);
    if (!res) return;
    threadgroup_barrier(mem_flags::mem_device);
    residual(x, mixes + row * 24, rw, ry + row * 5120, tmp, t);
    return;
  }
  mix += row * 24, y += row * 5120, q += row * 5120;
  float v[5], ss = 0;
  for (uint i = 0; i < 5; i++) {
    uint d = t + 1024 * i;
    v[i] = bf(mix[0] * x[d] + mix[1] * x[5120 + d] + mix[2] * x[10240 + d] + mix[3] * x[15360 + d]);
    ss += v[i] * v[i];
  }
  float r = rsqrt(tg_sum(ss, tmp, t, 1024) / 5120 + 1e-20f);
  for (uint i = 0; i < 5; i++) {
    uint d = t + 1024 * i;
    float o = bf(w[d] * (v[i] * r));
    y[d] = o;
    q[d] = fp8_act(o);
  }
}

// out[k] = bf16(post[k] y + sum_j comb[j][k] res[j]).
kernel void hc_post(device const float *y [[buffer(0)]], device const float *mix [[buffer(1)]],
                    device const bfloat *res [[buffer(2)]], device bfloat *out [[buffer(3)]],
                    uint2 i [[thread_position_in_grid]]) {
  uint d = i.x;
  y += i.y * 5120, mix += i.y * 24, res += i.y * 20480, out += i.y * 20480;
  for (uint k = 0; k < 4; k++) {
    float v = mix[4 + k] * y[d];
    for (uint j = 0; j < 4; j++) v += mix[8 + 4 * j + k] * res[j * 5120 + d];
    out[k * 5120 + d] = bfloat(bf(v));
  }
}

// Shared expert activation: h = bf16(silu(min(g, 10)) clamp(u, -10, 10)), FP8-quantized.
kernel void swiglu(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                   device float *h [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  float a = min(g[i], 10.0f), b = clamp(u[i], -10.0f, 10.0f);
  h[i] = fp8_act(bf(a / (1.0f + exp(-a)) * b));
}

// ---- attention ----

// Rotates the last 64 of n values (adjacent pairs as complex numbers) by the
// angles of one position; cs holds (cos, sin) pairs, 32 per position.
inline float rope1(float v, uint i, uint n, device const float2 *cs, bool inverse) {
  uint j = i - (n - 64);
  float other = simd_shuffle_xor(v, 1);
  if (i < n - 64) return v;
  float2 c = cs[j / 2];
  float s = inverse ? -c.y : c.y;
  return bf((j & 1) ? other * s + v * c.x : v * c.x - other * s);
}

// Window keys live in a buffer whose row for position p is (p - base) % mod:
// the 128-row ring in decoding, a row per position in prefill.
struct Win { uint pos, base, mod; };
inline uint win_row(uint p, constant Win &w) { return (p - w.base) % w.mod; }

// Window key: norm, RoPE and FP8 quantization, stored at its row as BF16,
// which holds the quantized value exactly. One threadgroup of 512 per token
// row.
kernel void kv_window(device const float *kv [[buffer(0)]], device const float *w [[buffer(1)]],
                      device const float2 *cs [[buffer(2)]], device bfloat *ring [[buffer(3)]],
                      constant Win &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  uint pos = p.pos + row;
  float v = kv[row * 512 + t];
  float r = rsqrt(tg_sum(v * v, tmp, t, 512) / 512 + 1e-20f);
  v = rope1(bf(w[t] * (v * r)), t, 512, cs + pos * 32, false);
  ring[win_row(pos, p) * 512 + t] = bfloat(fp8_act(v));
}

// Target ring and window coordinates for one row in kv_window_batch.
struct KvWinTarget {
  ulong ring;
  Win win;
  uint pad;
};

// Batched window key writer for m rows targeting distinct states/positions.
kernel void kv_window_batch(device const float *kv [[buffer(0)]], device const float *w [[buffer(1)]],
                            device const float2 *cs [[buffer(2)]], constant KvWinTarget *targets [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  KvWinTarget tgt = targets[row];
  uint pos = tgt.win.pos;
  float v = kv[row * 512 + t];
  float r = rsqrt(tg_sum(v * v, tmp, t, 512) / 512 + 1e-20f);
  v = rope1(bf(w[t] * (v * r)), t, 512, cs + pos * 32, false);
  ((device bfloat *)tgt.ring)[((pos - tgt.win.base) % tgt.win.mod) * 512 + t] = bfloat(fp8_act(v));
}

// Compressor: pools a group (ratio 2: softmax-gated over its two rows),
// normalizes, and writes the latent before RoPE (for the index keys) and the
// compressed key after RoPE and FP4 quantization (16 per E4M3 scale), packed
// or as BF16. Group g starts at position start + g ratio; its rows of kv and
// score are row0 + g ratio (and the next, for ratio 2). One threadgroup per
// group. packed: whether the rows, and index_key's keys, are written packed,
// not BF16. When page_shift > 0, `rows`/`keys` holds device page addresses and
// `slice_off` is this layer's byte offset within each page.
struct Groups {
  uint ratio, start, row0, packed;
  ulong slice_off;
  uint page_shift, pad;
};
kernel void compress(device const float *kv [[buffer(0)]], device const float *score [[buffer(1)]],
                     device const float *w [[buffer(2)]], device const float2 *cs [[buffer(3)]],
                     device float *latent [[buffer(4)]], device uchar *rows [[buffer(5)]],
                     constant Groups &g [[buffer(6)]], uint grp [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  uint2 p = uint2(g.ratio, g.start + grp * g.ratio);
  kv += (g.row0 + grp * g.ratio) * 512, score += (g.row0 + grp * g.ratio) * 512, latent += grp * 512;
  float v = kv[t];
  if (p.x == 2) {
    float a = score[t], b = score[512 + t], m = max(a, b);
    float ea = exp(a - m), eb = exp(b - m);
    v = bf((kv[t] * ea + kv[512 + t] * eb) / (ea + eb));
  }
  float r = rsqrt(tg_sum(v * v, tmp, t, 512) / 512 + 1e-20f);
  v = bf(w[t] * (v * r));
  latent[t] = v;
  v = rope1(v, t, 512, cs + p.y * 32, false);
  float amax = fabs(v);  // blocks of 16: half a simdgroup
  for (uint o = 1; o < 16; o <<= 1) amax = max(amax, simd_shuffle_xor(amax, o));
  float s = e4m3(max(amax, 6.0f * 0x1p-9f) / 6.0f), x = e2m1(clamp(v / s, -6.0f, 6.0f));
  uint idx = p.y / p.x;
  device uchar *dst = rows;
  uint slot = idx;
  if (g.page_shift) {
    device const ulong *addrs = (device const ulong *)rows;
    dst = (device uchar *)(addrs[idx >> g.page_shift] + g.slice_off);
    slot = idx & ((1u << g.page_shift) - 1u);
  }
  if (!g.packed) {
    ((device bfloat *)dst)[(ulong)slot * 512 + t] = bfloat(x * s);
    return;
  }
  uint code = e2m1_code(x);
  uint pair = code | simd_shuffle_down(code, 1) << 4;  // with the next value's
  device uchar *row = dst + (ulong)slot * COMP_ROW_BYTES;
  if (t % 2 == 0) row[t / 2] = uchar(pair);
  if (t % 16 == 0) row[COMP_SCALES + t / 16] = uchar(e4m3_code(s));
}

// Index key: k_norm, RoPE and FP4 quantization (32 per power of two),
// packed or as BF16 (Groups.packed). 128 threads.
kernel void index_key(device const float *k [[buffer(0)]], device const float *w [[buffer(1)]],
                      device const float2 *cs [[buffer(2)]], device uchar *keys [[buffer(3)]],
                      constant Groups &g [[buffer(4)]], uint grp [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  uint ratio = g.ratio, pos = g.start + grp * ratio;
  float v = k[grp * 128 + t];
  float r = rsqrt(tg_sum(v * v, tmp, t, 128) / 128 + 1e-20f);
  v = rope1(bf(w[t] * (v * r)), t, 128, cs + pos * 32, false);
  float s = fp4_scale(v), x = e2m1(clamp(v / s, -6.0f, 6.0f));
  uint idx = pos / ratio;
  device uchar *dst = keys;
  uint slot = idx;
  if (g.page_shift) {
    device const ulong *addrs = (device const ulong *)keys;
    dst = (device uchar *)(addrs[idx >> g.page_shift] + g.slice_off);
    slot = idx & ((1u << g.page_shift) - 1u);
  }
  if (!g.packed) {
    ((device bfloat *)dst)[(ulong)slot * 128 + t] = bfloat(x * s);
    return;
  }
  uint code = e2m1_code(x);
  uint pair = code | simd_shuffle_down(code, 1) << 4;  // with the next value's
  device uchar *key = dst + (ulong)slot * KEY_ROW_BYTES;
  if (t % 2 == 0) key[t / 2] = uchar(pair);
  if (t % 32 == 0) key[KEY_SCALES + t / 32] = uchar(as_type<uint>(s) >> 23);
}

// Index scores of one query over n compressed positions:
// score[t] = sum_h relu(q_h . k_t) w_h, with q rotated and FP4-quantized here.
// Query row r is at position pos + r and sees (pos + r + 1) / ratio rows.
// A threadgroup takes 256 positions: 32 blocks of 8, which are one word of a
// row's candidate bits. With candidate blocks it scores only its word's
// candidates, since index_topk reads no other score. The candidates take the
// threadgroup's first threads, so that the simdgroups beyond them do nothing.
// cand: words of a row's candidate bits, 0: none; packed: whether the index
// keys are packed, not BF16. When page_shift > 0, `keys` holds device page
// addresses and `slice_off` is this layer's byte offset within each page.
struct Index {
  uint pos, ratio, stride, cand, packed, page_shift;
  ulong slice_off;
};
inline uint nth_set_bit(uint bits, uint n) {  // the place of the bit that has n set bits below it
  for (uint i = 0; i < n; i++) bits &= bits - 1;
  return ctz(bits);
}
kernel void index_score(device const float *q [[buffer(0)]], device const float *wts [[buffer(1)]],
                        device const uchar *keys [[buffer(2)]], device const float2 *cs [[buffer(3)]],
                        device float *score [[buffer(4)]], constant Index &ix [[buffer(5)]],
                        device const uint *cand [[buffer(6)]],
                        uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float4 qs[32 * 32];
  uint row = g.y, blocks = ix.cand ? cand[row * ix.cand + g.x] : ~0u;
  if (!blocks) return;
  uint2 p = uint2((ix.pos + row + 1) / ix.ratio, ix.pos + row);
  q += row * 4096, wts += row * 32, score += row * ix.stride;
  threadgroup float ws[32];
  threadgroup float *qf = (threadgroup float *)qs;
  for (uint i = t; i < 4096; i += 256)  // each run of 32 is a simdgroup: one quantization block
    qf[i] = fp4_act(rope1(q[i], i % 128, 128, cs + p.y * 32, false));
  if (t < 32) ws[t] = bf(wts[t] * 0.015625f);  // softmax scale 128^-0.5 times 32^-0.5
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint block = t / 8;  // the thread's block among the word's candidates
  if (block >= popcount(blocks)) return;
  if (blocks != ~0u) block = nth_set_bit(blocks, block);
  uint gid = (g.x * 32 + block) * 8 + t % 8;
  if (gid >= p.x) return;
  ulong key_bytes = ix.packed ? KEY_ROW_BYTES : 128ul * 2;
  device const uchar *key;
  if (ix.page_shift) {
    device const ulong *addrs = (device const ulong *)keys;
    uint slot = gid & ((1u << ix.page_shift) - 1u);
    key = (device const uchar *)(addrs[gid >> ix.page_shift] + ix.slice_off) + (ulong)slot * key_bytes;
  } else {
    key = keys + (ulong)gid * key_bytes;
  }
  device const uint *kr = (device const uint *)key;
  uint scales = ix.packed ? kr[KEY_SCALES / 4] : 0;
  float acc[32];
  for (uint h = 0; h < 32; h++) acc[h] = 0;
  for (uint d = 0; d < 32; d++) {
    float4 k = ix.packed ? fp4x4(kr[d / 2] >> (d % 2 * 16)) * e8m0(uchar(scales >> (d / 8 * 8)))
                         : float4(((device const bfloat4 *)key)[d]);
    for (uint h = 0; h < 32; h++) acc[h] += dot(qs[h * 32 + d], k);
  }
  float total = 0;
  for (uint h = 0; h < 32; h++) total += max(acc[h], 0.0f) * ws[h];
  score[gid] = total;
}

// The top 512 of n scores in position order (radix select on order keys);
// returns the count in sel[-1]. One threadgroup of 1024.
inline uint order_key(float f) {
  uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

// Select the k-th largest order key one byte at a time. The first SIMD
// group carries the rank within the matching byte range in registers.
template <typename Keys>
inline uint kth_key(Keys keys, uint n, uint k, uint t, threadgroup atomic_uint *hist, threadgroup uint &prefix) {
  uint thr = 0, mask = 0;
  uint left = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (t < 256) atomic_store_explicit(&hist[t], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < n; i += 1024) {
      uint key = keys(i);
      if ((key & mask) == thr) atomic_fetch_add_explicit(&hist[(key >> shift) & 255], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The first SIMD group scans one stripe of the histogram at a time.
    if (t < 32) {
      for (uint stripe = 0; stripe < 256; stripe += 32) {
        uint b = 255 - stripe - t;
        uint count = atomic_load_explicit(&hist[b], memory_order_relaxed);
        uint sum = simd_sum(count);
        if (sum >= left) {
          uint prior = simd_prefix_exclusive_sum(count);
          bool chosen = prior < left && left <= prior + count;
          if (chosen) prefix = b;
          left -= simd_sum(chosen ? prior : 0u);
          break;
        }
        left -= sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    thr |= prefix << shift;
    mask |= 255u << shift;
  }
  return thr;
}

// A row's scores as order keys; with candidate blocks (layers after 20 beyond
// 2048 blocks), the positions outside them at -inf. Bit b of `cand` stands
// for positions 8b .. 8b + 7.
struct ScoreKeys {
  device const float *score;
  device const uint *cand;
  uint operator()(uint i) const {
    return order_key(!cand || ((cand[i >> 8] >> ((i >> 3) & 31)) & 1) ? score[i] : -INFINITY);
  }
};

// sel holds rows of 513: the count, then the indices.
kernel void index_topk(device const float *score [[buffer(0)]], device int *sel [[buffer(1)]],
                       constant Index &ix [[buffer(2)]], device const uint *cand [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]], uint group [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  // The 1024 threads form 32 SIMD groups. Number their work in scan order.
  uint t = group * 32 + lane;
  threadgroup atomic_uint hist[256];
  threadgroup uint prefix;
  threadgroup uint2 totals[32], offsets[32];
  ScoreKeys keys = {score + row * ix.stride, ix.cand ? cand + row * ix.cand : nullptr};
  sel += row * 513 + 1;
  uint n = (ix.pos + row + 1) / ix.ratio, k = min(n, 512u);
  if (n <= 512) {
    if (t == 0) sel[-1] = int(n);
    if (t < n) sel[t] = int(t);
    return;
  }
  uint thr = kth_key(keys, n, k, t, hist, prefix);
  // Select every key above the threshold, then the earliest ties that fit.
  uint per = (n + 1023) / 1024, begin = t * per, end = min(begin + per, n), above = 0, equal = 0;
  for (uint i = begin; i < end; i++) {
    uint key = keys(i);
    above += key > thr;
    equal += key == thr;
  }
  // Keep ties in position order. First scan within each SIMD group,
  // then scan the 32 totals to obtain each group's starting offset.
  uint ra = simd_prefix_exclusive_sum(above), re = simd_prefix_exclusive_sum(equal);
  if (lane == 31) totals[group] = uint2(ra + above, re + equal);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0) {
    uint2 v = totals[lane];
    offsets[lane] = uint2(simd_prefix_exclusive_sum(v.x), simd_prefix_exclusive_sum(v.y));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint ties = k - offsets[31].x - totals[31].x;
  ra += offsets[group].x;
  re += offsets[group].y;
  // output order by position: interleave above/equal keys as they occur
  uint out = ra + min(re, ties);
  for (uint i = begin; i < end; i++) {
    uint key = keys(i);
    bool take = key > thr || (key == thr && re++ < ties);
    if (take) sel[out++] = int(i);
  }
  if (t == 0) sel[-1] = int(k);
}

// Layer 20's candidate blocks of a row beyond 2048 blocks (its indexer's
// first level, inference/model.py select_candidate_blocks): blocks of 8
// positions scored by their best one, the block of the newest position
// always in, the 2048 best kept (with any tied with the 2048th), as the bits
// of `cand`. One threadgroup of 1024.
struct BlockKeys {
  device const float *score;
  uint n, last;
  uint operator()(uint b) const {
    if (b == last) return order_key(INFINITY);
    float m = score[b * 8];
    for (uint i = b * 8 + 1; i < min(b * 8 + 8, n); i++) m = max(m, score[i]);
    return order_key(m);
  }
};

kernel void cand_topk(device const float *score [[buffer(0)]], device uint *cand [[buffer(1)]],
                      constant Index &ix [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                      uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint t = group * 32 + lane;
  threadgroup atomic_uint hist[256];
  threadgroup uint prefix;
  uint n = (ix.pos + row + 1) / ix.ratio, nb = (n + 7) / 8;
  BlockKeys keys = {score + row * ix.stride, n, nb - 1};
  uint thr = nb > 2048 ? kth_key(keys, nb, 2048, t, hist, prefix) : 0;
  cand += row * ix.cand;
  for (uint w = t; w < ix.cand; w += 1024) {
    uint bits = 0;
    for (uint j = 0; j < 32; j++) bits |= uint(w * 32 + j < nb && keys(w * 32 + j) >= thr) << j;
    cand[w] = bits;
  }
}

// Sparse attention of 64 heads over the window ring and selected compressed
// rows, with each head's sink in the denominator. The heads share their keys
// (which are also the values), so a threadgroup takes several heads and
// reads each row once for them.
// Query row r at position pos + r attends to the window rows of positions
// pos + r - 127 .. pos + r (from position `first` on), and to its selected
// compressed rows if `comp_rows` is set.
// comp_rows: whether the row attends selected compressed rows; packed: whether
// those rows are packed, not BF16. When page_shift > 0, `comp` holds device
// page addresses and `slice_off` is this layer's byte offset within each page.
struct Att {
  Win win;
  uint first, comp_rows, packed;
  ulong slice_off;
  uint page_shift, pad;
};

// Decoding attention of one row over the rows it sees: the window, then the
// selected compressed rows, up to 640, in chunks of 64 and three passes: the
// scores and each chunk's maximum per head; the probabilities against the
// row's maximum (summed as they are, BF16 for the values, as the reference
// rounds them) times the values, per chunk; and the chunks' sums. The keys
// are also the values. Loads go to registers ahead of their use (the values'
// rows 8 at a time, the maxima and parts all at once): a load used as soon as
// it is issued costs a whole memory latency.
#define ATT_CHUNK 64
#define ATT_ROWS 640  // the window and the selected compressed rows, at most
inline uint att_rows(constant Att &at, device const int *sel, thread uint &lo, thread uint &nwin) {
  uint pos = at.win.pos;
  lo = max(pos >= 127 ? pos - 127 : 0u, at.first);  // the first window position
  nwin = pos + 1 - lo;
  return nwin + (at.comp_rows ? uint(sel[0]) : 0);
}
// Row r's index in its buffer: the ring for the window, comp for the rest.
inline uint att_index(uint r, uint lo, uint nwin, constant Att &at, device const int *sel) {
  return r < nwin ? win_row(lo + r, at.win) : uint(sel[1 + r - nwin]);
}

// Scores: a threadgroup takes 4 heads and two chunks; each of its 16
// simdgroups takes two rows at a time, which share the loads of the queries.
kernel void attend_scores(device const float *q [[buffer(0)]], device const bfloat *ring [[buffer(1)]],
                          device const uchar *comp [[buffer(2)]], device const int *sel [[buffer(3)]],
                          device const float2 *cs [[buffer(4)]], device float *sc [[buffer(5)]],
                          device float *cmax [[buffer(6)]], constant Att &at [[buffer(7)]],
                          uint2 gr [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 qs[4][128];
  threadgroup float s[4][2 * ATT_CHUNK], tmp[16];
  threadgroup ulong row_ptrs[2 * ATT_CHUNK];
  uint g = gr.x, pos = at.win.pos, lo, nwin;
  uint n = att_rows(at, sel, lo, nwin), r0 = gr.y * 2 * ATT_CHUNK, r1 = min(n, r0 + 2 * ATT_CHUNK);
  if (r0 >= n) return;
  if (t < r1 - r0) {
    uint r = r0 + t;
    uint idx = att_index(r, lo, nwin, at, sel);
    row_ptrs[t] = ulong(r < nwin ? ((device const uchar *)(ring + (ulong)idx * 512ul))
                                 : comp_row_ptr(comp, idx, at.packed, at.slice_off, at.page_shift));
  }
  for (uint i = t; i < 2048; i += 512) {
    uint h = i / 512, d = i % 512;
    ((threadgroup float *)qs)[i] = rope1(q[(g * 4 + h) * 512 + d], d, 512, cs + pos * 32, false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = r0 + 2 * sg; r < r1; r += 32) {  // rows r and r + 1 (r again, not stored, past r1)
    uint r2 = min(r + 1, r1 - 1);
    device const uchar *p0 = (device const uchar *)row_ptrs[r - r0];
    device const uchar *p1 = (device const uchar *)row_ptrs[r2 - r0];
    uint pk0 = r < nwin ? 0u : at.packed;
    uint pk1 = r2 < nwin ? 0u : at.packed;
    float4 d0 = 0, d1 = 0;
    for (uint i = lane; i < 128; i += 32) {
      float4 q0 = qs[0][i], q1 = qs[1][i], q2 = qs[2][i], q3 = qs[3][i];
      float4 a = comp_row_values(p0, i, pk0);
      float4 b = comp_row_values(p1, i, pk1);
      d0 += float4(dot(q0, a), dot(q1, a), dot(q2, a), dot(q3, a));
      d1 += float4(dot(q0, b), dot(q1, b), dot(q2, b), dot(q3, b));
    }
    d0 = float4(simd_sum(d0.x), simd_sum(d0.y), simd_sum(d0.z), simd_sum(d0.w)) * 0.044194173824159216f;
    d1 = float4(simd_sum(d1.x), simd_sum(d1.y), simd_sum(d1.z), simd_sum(d1.w)) * 0.044194173824159216f;
    if (lane < 4) s[lane][r - r0] = d0[lane], sc[(g * 4 + lane) * ATT_ROWS + r] = d0[lane];
    if (lane < 4 && r + 1 < r1) s[lane][r + 1 - r0] = d1[lane], sc[(g * 4 + lane) * ATT_ROWS + r + 1] = d1[lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint k = t / 256, h = t / 64 % 4, r = k * ATT_CHUNK + t % 64;  // chunk k, head h: simdgroups 8k + 2h, 8k + 2h + 1
  float v = simd_max(r0 + r < r1 ? s[h][r] : -INFINITY);
  if (lane == 0) tmp[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 8 && r0 + t / 4 * ATT_CHUNK < r1)
    cmax[(gr.y * 2 + t / 4) * 64 + g * 4 + t % 4] = max(tmp[t / 4 * 8 + t % 4 * 2], tmp[t / 4 * 8 + t % 4 * 2 + 1]);
}

// Adds rows j .. j1 - 1, of resolved row pointers `row_ptrs`, of the chunk from
// row r0, times their probabilities p (4 heads per float4), to the sums acc of
// 4 columns of the heads of hq, loading 8 rows at a time.
inline void att_values(uint packed, threadgroup const ulong *row_ptrs, uint j, uint j1,
                       uint r0, threadgroup const float4 (*p)[4], uint hq, uint col, thread float4 *acc) {
  for (; j + 8 <= j1; j += 8) {
    float4 x[8];
    for (uint u = 0; u < 8; u++)
      x[u] = comp_row_values((device const uchar *)row_ptrs[j + u - r0], col / 4, packed);
    for (uint u = 0; u < 8; u++) {
      float4 pv = p[j + u - r0][hq];
      acc[0] += pv.x * x[u], acc[1] += pv.y * x[u], acc[2] += pv.z * x[u], acc[3] += pv.w * x[u];
    }
  }
  for (; j < j1; j++) {
    float4 x = comp_row_values((device const uchar *)row_ptrs[j - r0], col / 4, packed), pv = p[j - r0][hq];
    acc[0] += pv.x * x, acc[1] += pv.y * x, acc[2] += pv.z * x, acc[3] += pv.w * x;
  }
}

// A chunk's part per head: 512 sums of probability times value, then the sum
// of its probabilities. A threadgroup takes 16 heads, two chunks and half of
// the columns; thread t takes chunk t / 256 and 4 columns of 4 heads.
kernel void attend_values(device const uchar *ring [[buffer(0)]], device const uchar *comp [[buffer(1)]],
                          device const int *sel [[buffer(2)]], device const float *sc [[buffer(3)]],
                          device const float *cmax [[buffer(4)]], device float *part [[buffer(5)]],
                          constant Att &at [[buffer(6)]],
                          uint2 gr [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 p[2][ATT_CHUNK][4];  // [chunk][row][head / 4]
  threadgroup float tmp[2][32], mxs[16];
  threadgroup ulong row_ptrs[2 * ATT_CHUNK];
  uint g = gr.x / 2, lo, nwin, n = att_rows(at, sel, lo, nwin), nc = (n + ATT_CHUNK - 1) / ATT_CHUNK;
  uint rc = gr.y * 2 * ATT_CHUNK;  // the first row of the two chunks
  if (rc >= n) return;
  if (t < min(n - rc, 2u * ATT_CHUNK)) {
    uint r = rc + t;
    uint idx = att_index(r, lo, nwin, at, sel);
    row_ptrs[t] = ulong(r < nwin ? (ring + (ulong)idx * 1024ul)
                                 : comp_row_ptr(comp, idx, at.packed, at.slice_off, at.page_shift));
  }
  if (t < 16) {  // head g 16 + t's maximum over the chunks
    float m[ATT_ROWS / ATT_CHUNK], mx = -INFINITY;
    for (uint k = 0; k < ATT_ROWS / ATT_CHUNK; k++) m[k] = cmax[min(k, nc - 1) * 64 + g * 16 + t];
    for (uint k = 0; k < nc; k++) mx = max(mx, m[k]);
    mxs[t] = mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg; i < 64; i += 16) {  // chunk i / 32, head i % 32 / 2, rows i % 2 * 32 + lane
    uint c = i / 32, h = i % 32 / 2, r = i % 2 * 32 + lane, row = rc + c * ATT_CHUNK + r;
    float e = 0;
    if (row < n) e = exp(sc[(g * 16 + h) * ATT_ROWS + row] - mxs[h]);
    ((threadgroup float *)p[c])[r * 16 + h] = bf(e);
    float v = simd_sum(e);
    if (lane == 0) tmp[c][i % 32] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c = t / 256, hq = t % 256 / 64, col = gr.x % 2 * 256 + t % 64 * 4;
  uint r0 = rc + c * ATT_CHUNK, r1 = min(n, r0 + ATT_CHUNK);
  if (r0 >= n) return;
  float4 acc[4] = {0, 0, 0, 0};
  att_values(0, row_ptrs + c * ATT_CHUNK, r0, min(r1, nwin), r0, p[c], hq, col, acc);
  att_values(at.packed, row_ptrs + c * ATT_CHUNK, max(r0, nwin), r1, r0, p[c], hq, col, acc);
  device float *out = part + ((gr.y * 2 + c) * 64 + g * 16 + hq * 4) * 514 + col;
  for (uint k = 0; k < 4; k++)
    *(device float2 *)(out + k * 514) = acc[k].xy, *(device float2 *)(out + k * 514 + 2) = acc[k].zw;
  if (gr.x % 2 == 0 && t % 256 < 16)
    part[((gr.y * 2 + c) * 64 + g * 16 + t % 256) * 514 + 512] = tmp[c][t % 256 * 2] + tmp[c][t % 256 * 2 + 1];
}

// The chunks' sums: a threadgroup takes a head and half of the columns,
// thread t two of them.
kernel void attend_combine(device const float *part [[buffer(0)]], device const float *cmax [[buffer(1)]],
                           device const float *sink [[buffer(2)]], device float *o [[buffer(3)]],
                           device const int *sel [[buffer(4)]], constant Att &at [[buffer(5)]],
                           uint2 gr [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float den;
  uint h = gr.x, col = gr.y * 256 + 2 * t, lo, nwin, n = att_rows(at, sel, lo, nwin);
  uint nc = (n + ATT_CHUNK - 1) / ATT_CHUNK;
  float2 v[ATT_ROWS / ATT_CHUNK], acc = 0;
  for (uint k = 0; k < ATT_ROWS / ATT_CHUNK; k++)
    v[k] = *(device const float2 *)(part + (min(k, nc - 1) * 64 + h) * 514 + col);
  if (t == 0) {
    float m[ATT_ROWS / ATT_CHUNK], s[ATT_ROWS / ATT_CHUNK], mx = -INFINITY, sum = 0;
    for (uint k = 0; k < ATT_ROWS / ATT_CHUNK; k++) {
      uint i = min(k, nc - 1) * 64 + h;
      m[k] = cmax[i], s[k] = part[i * 514 + 512];
    }
    for (uint k = 0; k < nc; k++) mx = max(mx, m[k]), sum += s[k];
    den = sum + exp(sink[h] - mx);
  }
  for (uint k = 0; k < nc; k++) acc += v[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  o[h * 512 + col] = bf(acc.x / den), o[h * 512 + col + 1] = bf(acc.y / den);
}

// Expand selected packed keys once per index source. Each thread writes
// four of the 512 BF16 values. The same vectors serve as keys and values.
// Selection lists are ordered by position. Rows after the first reuse its
// expansion for matching keys and retain their own causal selection order.
kernel void gather_selected_kv(device const uchar *pages [[buffer(0)]],
                              device const uint *selection [[buffer(1)]],
                              device bfloat4 *dst [[buffer(2)]], device uint *local_ids [[buffer(3)]],
                              constant ulong2 &layout [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]]) {
  constexpr uint top = 512, stride = top + 1, vectors = 512 / 4;
  uint row = group.y, i = group.x, start = row * stride;
  uint n = selection[start];
  if (!i && !t) local_ids[start] = n;
  if (i >= n) return;
  uint id = selection[start + 1 + i];
  if (row) {
    uint first = 0, end = selection[0];
    while (first < end) {
      uint mid = (first + end) >> 1;
      if (selection[1 + mid] < id) first = mid + 1;
      else end = mid;
    }
    if (first < selection[0] && selection[1 + first] == id) {
      if (!t) local_ids[start + 1 + i] = first;
      return;
    }
  }
  uint index = row * top + i;
  if (!t) local_ids[start + 1 + i] = index;
  device const uchar *src = comp_row_ptr(pages, id, 1u, layout.x, uint(layout.y));
  dst[index * vectors + t] = bfloat4(comp_row_values(src, t, 1u));
}

// Per-row buffers and window metadata for batched decoding/verification attention.
struct AttTarget {
  ulong q, ring, comp, sel, cs, o;
  Att at;
};

// Helper computing window start, window row count, and total attended rows.
inline uint att_rows_val(Att at, device const int *sel, thread uint &lo, thread uint &nwin) {
  uint pos = at.win.pos;
  lo = max(pos >= 127 ? pos - 127 : 0u, at.first);
  nwin = pos + 1 - lo;
  return nwin + (at.comp_rows ? uint(sel[0]) : 0);
}

// Helper computing the buffer row index for row r.
inline uint att_index_val(uint r, uint lo, uint nwin, Att at, device const int *sel) {
  return r < nwin ? (lo + r - at.win.base) % at.win.mod : uint(sel[1 + r - nwin]);
}

// Batched scores pass for m rows (grid.z = row), bit-exact with attend_scores.
kernel void attend_scores_batch(constant AttTarget *targets [[buffer(0)]], device float *sc [[buffer(1)]],
                                device float *cmax [[buffer(2)]], uint3 gr [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 qs[4][128];
  threadgroup float s[4][2 * ATT_CHUNK], tmp[16];
  threadgroup ulong row_ptrs[2 * ATT_CHUNK];
  AttTarget tgt = targets[gr.z];
  device const float *q = (device const float *)tgt.q;
  device const bfloat *ring = (device const bfloat *)tgt.ring;
  device const uchar *comp = (device const uchar *)tgt.comp;
  device const int *sel = (device const int *)tgt.sel;
  device const float2 *cs = (device const float2 *)tgt.cs;
  sc += (ulong)gr.z * 64 * ATT_ROWS;
  cmax += (ulong)gr.z * (ATT_ROWS / ATT_CHUNK) * 64;
  uint g = gr.x, pos = tgt.at.win.pos, lo, nwin;
  uint n = att_rows_val(tgt.at, sel, lo, nwin), r0 = gr.y * 2 * ATT_CHUNK, r1 = min(n, r0 + 2 * ATT_CHUNK);
  if (r0 >= n) return;
  if (t < r1 - r0) {
    uint r = r0 + t;
    uint idx = att_index_val(r, lo, nwin, tgt.at, sel);
    row_ptrs[t] = ulong(r < nwin ? ((device const uchar *)(ring + (ulong)idx * 512ul))
                                 : comp_row_ptr(comp, idx, tgt.at.packed, tgt.at.slice_off, tgt.at.page_shift));
  }
  for (uint i = t; i < 2048; i += 512) {
    uint h = i / 512, d = i % 512;
    ((threadgroup float *)qs)[i] = rope1(q[(g * 4 + h) * 512 + d], d, 512, cs + pos * 32, false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = r0 + 2 * sg; r < r1; r += 32) {
    uint r2 = min(r + 1, r1 - 1);
    device const uchar *p0 = (device const uchar *)row_ptrs[r - r0];
    device const uchar *p1 = (device const uchar *)row_ptrs[r2 - r0];
    uint pk0 = r < nwin ? 0u : tgt.at.packed;
    uint pk1 = r2 < nwin ? 0u : tgt.at.packed;
    float4 d0 = 0, d1 = 0;
    for (uint i = lane; i < 128; i += 32) {
      float4 q0 = qs[0][i], q1 = qs[1][i], q2 = qs[2][i], q3 = qs[3][i];
      float4 a = comp_row_values(p0, i, pk0);
      float4 b = comp_row_values(p1, i, pk1);
      d0 += float4(dot(q0, a), dot(q1, a), dot(q2, a), dot(q3, a));
      d1 += float4(dot(q0, b), dot(q1, b), dot(q2, b), dot(q3, b));
    }
    d0 = float4(simd_sum(d0.x), simd_sum(d0.y), simd_sum(d0.z), simd_sum(d0.w)) * 0.044194173824159216f;
    d1 = float4(simd_sum(d1.x), simd_sum(d1.y), simd_sum(d1.z), simd_sum(d1.w)) * 0.044194173824159216f;
    if (lane < 4) s[lane][r - r0] = d0[lane], sc[(g * 4 + lane) * ATT_ROWS + r] = d0[lane];
    if (lane < 4 && r + 1 < r1) s[lane][r + 1 - r0] = d1[lane], sc[(g * 4 + lane) * ATT_ROWS + r + 1] = d1[lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint k = t / 256, h = t / 64 % 4, r = k * ATT_CHUNK + t % 64;
  float v = simd_max(r0 + r < r1 ? s[h][r] : -INFINITY);
  if (lane == 0) tmp[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 8 && r0 + t / 4 * ATT_CHUNK < r1)
    cmax[(gr.y * 2 + t / 4) * 64 + g * 4 + t % 4] = max(tmp[t / 4 * 8 + t % 4 * 2], tmp[t / 4 * 8 + t % 4 * 2 + 1]);
}

// Batched values pass for m rows (grid.z = row), bit-exact with attend_values.
kernel void attend_values_batch(constant AttTarget *targets [[buffer(0)]], device const float *sc [[buffer(1)]],
                                device const float *cmax [[buffer(2)]], device float *part [[buffer(3)]],
                                uint3 gr [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 p[2][ATT_CHUNK][4];
  threadgroup float tmp[2][32], mxs[16];
  threadgroup ulong row_ptrs[2 * ATT_CHUNK];
  AttTarget tgt = targets[gr.z];
  device const uchar *ring = (device const uchar *)tgt.ring;
  device const uchar *comp = (device const uchar *)tgt.comp;
  device const int *sel = (device const int *)tgt.sel;
  sc += (ulong)gr.z * 64 * ATT_ROWS;
  cmax += (ulong)gr.z * (ATT_ROWS / ATT_CHUNK) * 64;
  part += (ulong)gr.z * (ATT_ROWS / ATT_CHUNK) * 64 * 514;
  uint g = gr.x / 2, lo, nwin, n = att_rows_val(tgt.at, sel, lo, nwin), nc = (n + ATT_CHUNK - 1) / ATT_CHUNK;
  uint rc = gr.y * 2 * ATT_CHUNK;
  if (rc >= n) return;
  if (t < min(n - rc, 2u * ATT_CHUNK)) {
    uint r = rc + t;
    uint idx = att_index_val(r, lo, nwin, tgt.at, sel);
    row_ptrs[t] = ulong(r < nwin ? (ring + (ulong)idx * 1024ul)
                                 : comp_row_ptr(comp, idx, tgt.at.packed, tgt.at.slice_off, tgt.at.page_shift));
  }
  if (t < 16) {
    float m[ATT_ROWS / ATT_CHUNK], mx = -INFINITY;
    for (uint k = 0; k < ATT_ROWS / ATT_CHUNK; k++) m[k] = cmax[min(k, nc - 1) * 64 + g * 16 + t];
    for (uint k = 0; k < nc; k++) mx = max(mx, m[k]);
    mxs[t] = mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg; i < 64; i += 16) {
    uint c = i / 32, h = i % 32 / 2, r = i % 2 * 32 + lane, row = rc + c * ATT_CHUNK + r;
    float e = 0;
    if (row < n) e = exp(sc[(g * 16 + h) * ATT_ROWS + row] - mxs[h]);
    ((threadgroup float *)p[c])[r * 16 + h] = bf(e);
    float v = simd_sum(e);
    if (lane == 0) tmp[c][i % 32] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c = t / 256, hq = t % 256 / 64, col = gr.x % 2 * 256 + t % 64 * 4;
  uint r0 = rc + c * ATT_CHUNK, r1 = min(n, r0 + ATT_CHUNK);
  if (r0 >= n) return;
  float4 acc[4] = {0, 0, 0, 0};
  att_values(0, row_ptrs + c * ATT_CHUNK, r0, min(r1, nwin), r0, p[c], hq, col, acc);
  att_values(tgt.at.packed, row_ptrs + c * ATT_CHUNK, max(r0, nwin), r1, r0, p[c], hq, col, acc);
  device float *out = part + ((gr.y * 2 + c) * 64 + g * 16 + hq * 4) * 514 + col;
  for (uint k = 0; k < 4; k++)
    *(device float2 *)(out + k * 514) = acc[k].xy, *(device float2 *)(out + k * 514 + 2) = acc[k].zw;
  if (gr.x % 2 == 0 && t % 256 < 16)
    part[((gr.y * 2 + c) * 64 + g * 16 + t % 256) * 514 + 512] = tmp[c][t % 256 * 2] + tmp[c][t % 256 * 2 + 1];
}

// Batched combine pass for m rows (grid.z = row), bit-exact with attend_combine.
kernel void attend_combine_batch(constant AttTarget *targets [[buffer(0)]], device const float *part [[buffer(1)]],
                                 device const float *cmax [[buffer(2)]], device const float *sink [[buffer(3)]],
                                 uint3 gr [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float den;
  AttTarget tgt = targets[gr.z];
  device const int *sel = (device const int *)tgt.sel;
  device float *o = (device float *)tgt.o;
  part += (ulong)gr.z * (ATT_ROWS / ATT_CHUNK) * 64 * 514;
  cmax += (ulong)gr.z * (ATT_ROWS / ATT_CHUNK) * 64;
  uint h = gr.x, col = gr.y * 256 + 2 * t, lo, nwin, n = att_rows_val(tgt.at, sel, lo, nwin);
  uint nc = (n + ATT_CHUNK - 1) / ATT_CHUNK;
  float2 v[ATT_ROWS / ATT_CHUNK], acc = 0;
  for (uint k = 0; k < ATT_ROWS / ATT_CHUNK; k++)
    v[k] = *(device const float2 *)(part + (min(k, nc - 1) * 64 + h) * 514 + col);
  if (t == 0) {
    float m[ATT_ROWS / ATT_CHUNK], s[ATT_ROWS / ATT_CHUNK], mx = -INFINITY, sum = 0;
    for (uint k = 0; k < ATT_ROWS / ATT_CHUNK; k++) {
      uint i = min(k, nc - 1) * 64 + h;
      m[k] = cmax[i], s[k] = part[i * 514 + 512];
    }
    for (uint k = 0; k < nc; k++) mx = max(mx, m[k]), sum += s[k];
    den = sum + exp(sink[h] - mx);
  }
  for (uint k = 0; k < nc; k++) acc += v[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  o[h * 512 + col] = bf(acc.x / den), o[h * 512 + col + 1] = bf(acc.y / den);
}

// Attention of many query rows (prefill) on the matrix units: a threadgroup
// of 256 threads takes one row and 32 heads and runs over the row's rows of
// keys in chunks of 32 with an online softmax. The matrix units read the
// queries (with RoPE, as BF16, as the reference holds them: q_rope) from
// device memory; the 512 columns of a chunk's keys go through threadgroup
// memory in slices of 128, two at a time, each pair loaded into registers
// while the products of the pair before run. The keys are also the values:
// the last pair staged for a chunk's scores serves its values first, so a
// chunk stages three pairs.
kernel void q_rope(device const float *q [[buffer(0)]], device const float2 *cs [[buffer(1)]],
                   device bfloat *qb [[buffer(2)]], constant uint &pos [[buffer(3)]],
                   uint2 i [[thread_position_in_grid]]) {
  qb[i.y * 32768 + i.x] = bfloat(rope1(q[i.y * 32768 + i.x], i.x % 512, 512, cs + (pos + i.y) * 32, false));
}
struct Keys { bfloat4 v[4]; };  // a thread's share of a chunk's slice: rows t / 32 + 8 i, columns 4 (t % 32)..
inline Keys keys_load(device const bfloat *ring, device const uchar *comp, uint packed, threadgroup const uint *rows,
                      uint r0, uint n, uint ds, uint t) {
  Keys c;
  for (uint i = 0; i < 4; i++) {
    uint r = r0 + t / 32 + 8 * i, row = r < n ? rows[r] : 0, col = ds * 32 + t % 32;
    c.v[i] = r >= n ? bfloat4(0)
             : row < 0x80000000u ? ((device const bfloat4 *)(ring + row * 512))[col]
                                 : bfloat4(comp_values(comp, row & 0x7FFFFFFFu, col, packed));
  }
  return c;
}
inline Keys keys_load_ptrs(threadgroup const ulong *row_ptrs, uint nwin, uint packed,
                           uint r0, uint n, uint ds, uint t) {
  Keys c;
  uint col = ds * 32 + t % 32;
  for (uint i = 0; i < 4; i++) {
    uint r = r0 + t / 32 + 8 * i;
    c.v[i] = r >= n ? bfloat4(0)
             : r < nwin ? ((device const bfloat4 *)row_ptrs[r])[col]
                        : bfloat4(comp_row_values((device const uchar *)row_ptrs[r], col, packed));
  }
  return c;
}
inline void keys_store(threadgroup bfloat *kv, Keys c, uint t) {
  for (uint i = 0; i < 4; i++) *(threadgroup bfloat4 *)(kv + (t / 32 + 8 * i) * 128 + (t % 32) * 4) = c.v[i];
}
kernel void attend_m(device const bfloat *qb [[buffer(0)]], device const bfloat *ring [[buffer(1)]],
                     device const uchar *comp [[buffer(2)]], device const int *sel [[buffer(3)]],
                     device const float *sink [[buffer(4)]], device float *o [[buffer(5)]],
                     constant Att &at [[buffer(6)]], uint2 gr [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat kv[2][32 * 128], ps[32 * 32];
  threadgroup float ss[32 * 32], mx[32], sum[32], rescale[32];
  threadgroup ulong row_ptrs[640];
  uint h0 = gr.x * 32, pos = at.win.pos + gr.y;
  o += gr.y * 32768, sel += gr.y * 513 + 1;
  uint lo = max(pos >= 127 ? pos - 127 : 0u, at.first);
  uint nwin = pos + 1 - lo, ncomp = at.comp_rows ? uint(sel[-1]) : 0, n = nwin + ncomp;
  for (uint r = t; r < n; r += 256) {
    if (r < nwin)
      row_ptrs[r] = ulong((device const uchar *)(ring + (ulong)win_row(lo + r, at.win) * 512ul));
    else
      row_ptrs[r] = ulong(comp_row_ptr(comp, uint(sel[r - nwin]), at.packed, at.slice_off, at.page_shift));
  }
  if (t < 32) mx[t] = -1e30f, sum[t] = 0;
  constexpr auto sdesc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto odesc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<sdesc, execution_simdgroups<8>> sop;
  matmul2d<odesc, execution_simdgroups<8>> oop;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq((device bfloat *)qb + gr.y * 32768 + h0 * 512, dextents<int32_t, 2>(512, 32));
  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tk(kv[0], extents<int32_t, 128, 32>());
  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tk1(kv[1], extents<int32_t, 128, 32>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline> tp(ps, extents<int32_t, 32, 32>());
  auto acc0 = oop.get_destination_cooperative_tensor<decltype(tp), decltype(tk), float>();
  auto acc1 = oop.get_destination_cooperative_tensor<decltype(tp), decltype(tk), float>();
  auto acc2 = oop.get_destination_cooperative_tensor<decltype(tp), decltype(tk), float>();
  auto acc3 = oop.get_destination_cooperative_tensor<decltype(tp), decltype(tk), float>();
  for (uint16_t i = 0; i < acc0.get_capacity(); i++)
    if (acc0.is_valid_element(i)) acc0[i] = acc1[i] = acc2[i] = acc3[i] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Keys ka = keys_load_ptrs(row_ptrs, nwin, at.packed, 0, n, 0, t),
       kb = keys_load_ptrs(row_ptrs, nwin, at.packed, 0, n, 1, t);
  for (uint r0 = 0; r0 < n; r0 += 32) {
    auto sc = sop.get_destination_cooperative_tensor<decltype(tq.slice(0, 0)), decltype(tk), float>();
    for (uint16_t i = 0; i < sc.get_capacity(); i++)
      if (sc.is_valid_element(i)) sc[i] = 0;
    for (uint ds = 0; ds < 4; ds += 2) {  // scores: the chunk's keys, two slices of 128 columns at a time
      keys_store(kv[0], ka, t), keys_store(kv[1], kb, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // the next pair; after the last, the first again, for the values
      ka = keys_load_ptrs(row_ptrs, nwin, at.packed, r0, n, (ds + 2) % 4, t),
      kb = keys_load_ptrs(row_ptrs, nwin, at.packed, r0, n, (ds + 3) % 4, t);
      auto q0 = tq.slice(ds * 128, 0), q1 = tq.slice(ds * 128 + 128, 0);
      sop.run(q0, tk, sc);
      sop.run(q1, tk1, sc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < sc.get_capacity(); i++)
      if (sc.is_valid_element(i)) {
        auto a = sc.get_multidimensional_index(i);
        ss[a[1] * 32 + a[0]] = r0 + a[0] < n ? sc[i] * 0.044194173824159216f : -INFINITY;
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Parallel online softmax across all 8 simdgroups (4 heads per simdgroup,
    // 32 lanes per head) preserving bit-exact sequential sum order per head.
    uint sg = t >> 5, lane = t & 31u;
    for (uint hd = sg; hd < 32u; hd += 8u) {
      float sv = ss[hd * 32u + lane];
      float m = max(mx[hd], simd_max(sv));
      float e = exp(sv - m);
      ps[hd * 32u + lane] = bfloat(e);
      ss[hd * 32u + lane] = e;
      if (lane == 0u) {
        float f = exp(mx[hd] - m);
        rescale[hd] = f;
        mx[hd] = m;
        sum[hd] *= f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32u) {
      float s2 = sum[t];
      for (uint j = 0; j < 32u; j++) s2 += ss[t * 32u + j];
      sum[t] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < acc0.get_capacity(); i++)
      if (acc0.is_valid_element(i)) {
        float f = rescale[acc0.get_multidimensional_index(i)[1]];
        acc0[i] *= f, acc1[i] *= f, acc2[i] *= f, acc3[i] *= f;
      }
    // values: the same rows; slices 2 and 3 are staged, then 0 and 1 again
    oop.run(tp, tk, acc2);
    oop.run(tp, tk1, acc3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    keys_store(kv[0], ka, t), keys_store(kv[1], kb, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r0 + 32 < n)
      ka = keys_load_ptrs(row_ptrs, nwin, at.packed, r0 + 32, n, 0, t),
      kb = keys_load_ptrs(row_ptrs, nwin, at.packed, r0 + 32, n, 1, t);
    oop.run(tp, tk, acc0);
    oop.run(tp, tk1, acc1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint16_t i = 0; i < acc0.get_capacity(); i++)
    if (acc0.is_valid_element(i)) {
      auto a = acc0.get_multidimensional_index(i);
      uint h = a[1], d = a[0];
      float den = sum[h] + exp(sink[h0 + h] - mx[h]);
      device float *out = o + (h0 + h) * 512 + d;
      out[0] = bf(acc0[i] / den), out[128] = bf(acc1[i] / den), out[256] = bf(acc2[i] / den), out[384] = bf(acc3[i] / den);
    }
}

// Attention output: inverse RoPE per head, then FP8 quantization.
kernel void attn_out(device const float *o [[buffer(0)]], device const float2 *cs [[buffer(1)]],
                     device float *q [[buffer(2)]], constant uint &pos [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  float v = rope1(o[i], i % 512, 512, cs + (pos + i / 32768) * 32, true);
  q[i] = fp8_act(v);
}

// Batched attention output for m rows at arbitrary per-row positions.
kernel void attn_out_batch(device const float *o [[buffer(0)]], device const float2 *cs [[buffer(1)]],
                           device float *q [[buffer(2)]], constant uint *positions [[buffer(3)]],
                           uint2 gi [[thread_position_in_grid]]) {
  uint idx = gi.y * 32768 + gi.x;
  float v = rope1(o[idx], gi.x % 512, 512, cs + positions[gi.y] * 32, true);
  q[idx] = fp8_act(v);
}

// ---- routing ----

// sqrt(softplus) scores over n experts; the bias selects the top k, and if
// they are weighted, the unbiased scores weight them (normalized, times 1.5).
// One threadgroup of n threads (n % 32 == 0, n <= 384; k <= 32, weighted
// k <= 8) per row of a routing, up to 3 routings of the same rows in one
// dispatch (grid y): routing j's logits, bias and indices at buffers 3 j to
// 3 j + 2. Row r reads its n logits at logits + r n and writes its indices
// at idx + r stride and weights at idx + r stride + 8. A prediction writes
// the k best indices only. Simdgroup 0 selects: lane i holds the keys of
// experts i, i + 32, ..., and each step takes the largest key left, the
// lowest expert on ties.
struct Route { uint k, stride, n, weighted; };
kernel void route(device const float *lg0 [[buffer(0)]], device const float *bias0 [[buffer(1)]],
                  device int *idx0 [[buffer(2)]], device const float *lg1 [[buffer(3)]],
                  device const float *bias1 [[buffer(4)]], device int *idx1 [[buffer(5)]],
                  device const float *lg2 [[buffer(6)]], device const float *bias2 [[buffer(7)]],
                  device int *idx2 [[buffer(8)]], constant Route *rps [[buffer(9)]],
                  device const float *vl0 [[buffer(10)]], device const float *vl1 [[buffer(11)]],
                  device const float *vl2 [[buffer(12)]], device const uchar *img [[buffer(13)]],
                  uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float key[384], score[384];
  constant Route &rp = rps[g.y];
  device const float *logits = g.y == 0 ? lg0 : g.y == 1 ? lg1 : lg2, *bias = g.y == 0 ? bias0 : g.y == 1 ? bias1 : bias2;
  if (img[g.x]) bias = g.y == 0 ? vl0 : g.y == 1 ? vl1 : vl2;  // a row inside an image span: bias_vl
  device int *idx = (g.y == 0 ? idx0 : g.y == 1 ? idx1 : idx2) + g.x * rp.stride;
  logits += g.x * rp.n;
  float l = logits[t], u = exp(l), v = 1.0f + u;  // softplus; log1p(u) by Goldberg's rearrangement
  float sc = sqrt(l > 20.0f ? l : v == 1.0f ? u : log(v) * u / (v - 1.0f));
  key[t] = sc + bias[t], score[t] = sc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t >= 32) return;
  float kv[12];
  for (uint i = 0; i < 12; i++) kv[i] = t + 32 * i < rp.n ? key[t + 32 * i] : -INFINITY;
  uint pick = 0;  // lane k: the k-th expert picked
  for (uint k = 0; k < rp.k; k++) {
    float v = kv[0];
    uint a = t;
    for (uint i = 1; i < 12; i++)
      if (kv[i] > v) v = kv[i], a = t + 32 * i;
    for (uint o = 16; o; o >>= 1) {
      float v2 = simd_shuffle_xor(v, o);
      uint a2 = simd_shuffle_xor(a, o);
      if (v2 > v || (v2 == v && a2 < a)) v = v2, a = a2;
    }
    if (t == k) pick = a;
    for (uint i = 0; i < 12; i++)
      if (t + 32 * i == a) kv[i] = -INFINITY;
  }
  if (!rp.weighted) {
    if (t < rp.k) idx[t] = int(pick);
    return;
  }
  float w = t < rp.k ? score[pick] : 0, sum = 0;
  for (uint k = 0; k < rp.k; k++) sum += simd_shuffle(w, k);
  if (t < rp.k) idx[t] = int(pick), ((device float *)idx)[8 + t] = w / (sum + 1e-20f) * 1.5f;
}

// The thread with the largest v, the lowest one on ties; -1 if every v is -inf.
inline int tg_argmax(float v, uint t, uint n, threadgroup float *val, threadgroup uint *arg) {
  uint a = t;
  for (uint o = 16; o; o >>= 1) {
    float v2 = simd_shuffle_xor(v, o);
    uint a2 = simd_shuffle_xor(a, o);
    if (v2 > v || (v2 == v && a2 < a)) v = v2, a = a2;
  }
  if (t % 32 == 0) val[t / 32] = v, arg[t / 32] = a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint b = 0;
  for (uint i = 1; i < n / 32; i++)
    if (val[i] > val[b] || (val[i] == val[b] && arg[i] < arg[b])) b = i;
  int r = val[b] == -INFINITY ? -1 : int(arg[b]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// Keeps the GPU's clock up while decoding waits for the SSD: one simdgroup
// counting for a bounded number of iterations (gpu_keep_clock_up).
kernel void spin(constant uint &iters [[buffer(0)]], device float *out [[buffer(1)]], uint t [[thread_position_in_grid]]) {
  float x = float(t);
  for (uint i = 0; i < iters; i++) x = fma(x, 1.0000001f, 0.5f);
  if (x == 1.2345f) out[0] = x;  // never true: keeps the loop
}

// ---- the DSpark draft ----

// The draft's input from a target layer (part 0 to 2): the mean of the row's
// four streams, as BF16, into its third of a row of 3 x 5120.
kernel void hc_mean(device const bfloat *h [[buffer(0)]], device float *out [[buffer(1)]],
                    constant uint &part [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
  h += i.y * 20480, out += i.y * 15360 + part * 5120;
  out[i.x] = bf((float(h[i.x]) + float(h[5120 + i.x]) + float(h[10240 + i.x]) + float(h[15360 + i.x])) * 0.25f);
}

// The Markov head's bias for the previous drafted token: logits[v] +=
// head[v] . embed[token] over 256 BF16 values, in FP32. A simdgroup per
// vocabulary row, eight values per lane.
kernel void markov(device const ushort *embed [[buffer(0)]], device const ushort *head [[buffer(1)]],
                   device const int *tok [[buffer(2)]], device float *logits [[buffer(3)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  uint v = tg * 8 + sg;
  uint4 a = ((device const uint4 *)(embed + uint(tok[0]) * 256))[lane], b = ((device const uint4 *)(head + v * 256))[lane];
  float s = 0;
  for (uint i = 0; i < 4; i++)
    s += as_type<float>(a[i] << 16) * as_type<float>(b[i] << 16) + as_type<float>(a[i] & 0xFFFF0000u) * as_type<float>(b[i] & 0xFFFF0000u);
  s = simd_sum(s);
  if (lane == 0) logits[v] += s;
}

// DSpark predicts acceptance from the pre-normalization residual and the
// previous token's Markov embedding. Each lane handles one embedding element.
kernel void dspark_confidence(device const bfloat *h [[buffer(0)]], device const float *mix [[buffer(1)]],
                              device const bfloat *embed [[buffer(2)]], device const int *tokens [[buffer(3)]],
                              device const float *weight [[buffer(4)]], device float *logits [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  constexpr uint dim = 5120, rank = 256, streams = 4, mix_stride = 24;
  threadgroup float tmp[rank / 32];
  h += row * streams * dim;
  mix += row * mix_stride;
  float sum = float(embed[uint(tokens[row]) * rank + t]) * weight[dim + t];
  for (uint d = t; d < dim; d += rank) {
    float v = bf(mix[0] * h[d] + mix[1] * h[dim + d] + mix[2] * h[2 * dim + d] + mix[3] * h[3 * dim + d]);
    sum += v * weight[d];
  }
  sum = tg_sum(sum, tmp, t, rank);
  if (t == 0) logits[row] = sum;
}

// The first index of the largest of n values, into out[0]. One threadgroup
// of 1024.
kernel void argmax(device const float *x [[buffer(0)]], device int *out [[buffer(1)]],
                   constant uint &n [[buffer(2)]], uint t [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32];
  threadgroup uint bi[32];
  float v = -INFINITY;
  uint a = 0;
  for (uint i = t; i < n; i += 1024)
    if (x[i] > v) v = x[i], a = i;
  for (uint o = 16; o; o >>= 1) {
    float v2 = simd_shuffle_xor(v, o);
    uint a2 = simd_shuffle_xor(a, o);
    if (v2 > v || (v2 == v && a2 < a)) v = v2, a = a2;
  }
  if (lane == 0) bv[sg] = v, bi[sg] = a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    uint b = 0;
    for (uint i = 1; i < 32; i++)
      if (bv[i] > bv[b] || (bv[i] == bv[b] && bi[i] < bi[b])) b = i;
    out[0] = int(bi[b]);
  }
}

// ---- Engram ----

// Dequantizes the 24 fetched rows (E4M3 codes, UE8M0 per 32) to BF16, then
// quantizes them for the FP8 product.
kernel void engram_rows(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                        device float *x [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint r = i / 256, c = i % 256;
  uint b = codes[r * 256 + c];
  float v = fp8x4(b).x * 256.0f * e8m0(scales[r * 8 + c / 32]);
  x[i] = fp8_act(bf(v));
}

// h_c += sigmoid(signed sqrt(normalized h_c . (qk_c key_c))) value. One
// threadgroup of 1024 per stream.
kernel void engram_gate(device bfloat *h [[buffer(0)]], device const float *kv [[buffer(1)]],
                        device const float *qk [[buffer(2)]], device const uchar *img [[buffer(3)]],
                        uint2 gp [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  if (img[gp.y]) return;  // a row inside an image span: the gate is shut, the row passes through
  uint c = gp.x;
  h += gp.y * 20480, kv += gp.y * 25600;
  float hh = 0, kk = 0, dot = 0;
  for (uint d = t; d < 5120; d += 1024) {
    float x = h[c * 5120 + d], k = kv[c * 5120 + d];
    hh += x * x;
    kk += k * k;
    dot += x * qk[c * 5120 + d] * k;
  }
  hh = tg_sum(hh, tmp, t, 1024);
  kk = tg_sum(kk, tmp, t, 1024);
  dot = tg_sum(dot, tmp, t, 1024);
  float g = dot * rsqrt(hh / 5120 + 1e-20f) * rsqrt(kk / 5120 + 1e-20f) * 0.013975424859373685f;
  g = 1.0f / (1.0f + exp(-copysign(sqrt(max(fabs(g), 1e-6f)), g)));
  for (uint d = t; d < 5120; d += 1024) h[c * 5120 + d] = bfloat(bf(float(h[c * 5120 + d]) + g * kv[20480 + d]));
}

// ---- matrix products for many rows (prefill) ----
//
// A threadgroup of 4 simdgroups computes a tile of the product with the GPU's
// matrix units (Metal tensor operations), from BF16 tiles of the activations
// and of the dequantized weights, both exact in BF16, accumulating in FP32.

struct MM { uint m, n, k, round, lda, ldy; };  // lda, ldy: row strides of x and y

// Tile dimensions and L2 swizzle width for direct-weight BF16 matrix products.
constant constexpr uint MM_BF16_TILE_M = 64, MM_BF16_TILE_N = 64,
                        MM_BF16_TILE_K = 64, MM_BF16_SWIZZLE_N = 8;

// 64 rows x 64 columns of x (float) as BF16, eight four-float chunks per
// thread. As in the experts' kernels, a K step's loads are issued before the
// previous step's products and stored after them.
struct X8 { float4 v[8]; };
inline X8 x_load(device const float *x, uint m0, uint m, uint lda, uint k0, uint t) {
  X8 c;
  for (uint i = 0; i < 8; i++) {
    uint r = m0 + t / 16 + 8 * i;
    c.v[i] = r < m ? *(device const float4 *)(x + (ulong)r * lda + k0 + (t % 16) * 4) : float4(0);
  }
  return c;
}
inline void x_store(threadgroup bfloat *xs, X8 c, uint t) {
  for (uint i = 0; i < 8; i++) *(threadgroup bfloat4 *)(xs + (t / 16 + 8 * i) * 64 + (t % 16) * 4) = bfloat4(c.v[i]);
}

// FP8 E4M3 weights with 32 x 32 block scales: two sixteen-byte chunks of W
// per thread and K step.
struct W8 { uint4 q[2]; float sc[2]; };
inline W8 fp8_load(device const uchar *w, device const uchar *s, uint n0, uint n, uint k, uint k0, uint t) {
  W8 c;
  for (uint i = 0; i < 2; i++) {
    uint r = n0 + t / 4 + 32 * i, j = k0 + (t % 4) * 16;
    c.q[i] = r < n ? *(device const uint4 *)(w + r * k + j) : uint4(0);
    c.sc[i] = r < n ? e8m0(s[(r / 32) * (k / 32) + j / 32]) * 256.0f : 0.0f;
  }
  return c;
}
inline void fp8_store(threadgroup bfloat *ws, W8 c, uint t) {
  for (uint i = 0; i < 2; i++) {
    threadgroup bfloat4 *d = (threadgroup bfloat4 *)(ws + (t / 4 + 32 * i) * 64 + (t % 4) * 16);
    uint u[4] = {c.q[i].x, c.q[i].y, c.q[i].z, c.q[i].w};
    for (uint b = 0; b < 4; b++) d[b] = bfloat4(ds_fp8_pairs(u[b]) * c.sc[i]);
  }
}

// Tile dimensions and L2 swizzle width for FP8 matrix products.
constant constexpr uint MM_FP8_TILE_M = 128, MM_FP8_TILE_N = 64,
                        MM_FP8_TILE_K = 64, MM_FP8_SWIZZLE_N = 8;

// The matrix units read x as BF16 from device memory (x_bf16, rows padded to
// 128), and the dequantized weights from an 8 KiB threadgroup tile (4 TGs/core)
// with 1D N-grouped L2 swizzling in grid.x and optional group index in grid.y.
kernel void mm_fp8(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                   device const bfloat *x [[buffer(2)]], device float *y [[buffer(3)]],
                   constant MM &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat ws[64 * 64];
  constexpr auto desc = matmul2d_descriptor(
      64, MM_FP8_TILE_N, MM_FP8_TILE_K, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  uint tiles_m = (p.m + MM_FP8_TILE_M - 1u) / MM_FP8_TILE_M;
  uint tiles_n = (p.n + MM_FP8_TILE_N - 1u) / MM_FP8_TILE_N;
  uint group_tiles = tiles_m * MM_FP8_SWIZZLE_N;
  uint g_idx = tg.x / group_tiles;
  uint rem = tg.x - g_idx * group_tiles;
  uint gn0 = g_idx * MM_FP8_SWIZZLE_N;
  uint gwidth = min(MM_FP8_SWIZZLE_N, tiles_n - gn0);
  uint tn = gn0 + (rem % gwidth);
  uint tm = rem / gwidth;
  uint m0 = tm * MM_FP8_TILE_M, n0 = tn * MM_FP8_TILE_N;
  uint m_pad = tiles_m * MM_FP8_TILE_M;

  uint grp = tg.y;
  w += (ulong)grp * p.n * p.k;
  s += (ulong)grp * (p.n / 32u) * (p.k / 32u);
  x += (ulong)grp * m_pad * p.k;
  y += (ulong)grp * p.n;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      (device bfloat *)x, dextents<int32_t, 2>(p.k, m_pad));
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tw(
      ws, extents<int32_t, 64, 64>());
  auto c0 = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
  for (uint16_t i = 0; i < c0.get_capacity(); i++)
    if (c0.is_valid_element(i)) c0[i] = 0, c1[i] = 0;
  W8 wc = fp8_load(w, s, n0, p.n, p.k, 0, t);
  for (uint k0 = 0; k0 < p.k; k0 += MM_FP8_TILE_K) {
    fp8_store(ws, wc, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + MM_FP8_TILE_K < p.k) wc = fp8_load(w, s, n0, p.n, p.k, k0 + MM_FP8_TILE_K, t);
    auto a = tx.slice(k0, m0);
    op.run(a, tw, c0);
    if (m0 + 64u < p.m) {
      auto b = tx.slice(k0, m0 + 64u);
      op.run(b, tw, c1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint16_t i = 0; i < c0.get_capacity(); i++)
    if (c0.is_valid_element(i)) {
      auto at = c0.get_multidimensional_index(i);
      uint col = n0 + at[0];
      for (uint h = 0; h < 2u; h++) {
        uint row = m0 + 64u * h + at[1];
        float v = h ? c1[i] : c0[i];
        if (row < p.m && col < p.n) y[(ulong)row * p.ldy + col] = p.round ? bf(v) : v;
      }
    }
}
// m rows of k values (row stride lda) as BF16, in groups along grid.z (group
// stride m_pad rows in y, k floats in x).
kernel void x_bf16(device const float4 *x [[buffer(0)]], device bfloat4 *y [[buffer(1)]],
                   constant uint3 &klm [[buffer(2)]], uint3 i [[thread_position_in_grid]]) {
  ulong k4 = klm.x / 4u, lda4 = klm.y / 4u, m_pad = klm.z;
  y[((ulong)i.z * m_pad + i.y) * k4 + i.x] = bfloat4(x[(ulong)i.y * lda4 + (ulong)i.z * k4 + i.x]);
}

// BF16 matrix product: y[m, n] = x[m, k] @ w[n, k]^T with optional BF16
// rounding. Stages 64x64 FP32->BF16 input tiles in 8 KiB threadgroup memory
// and reads BF16 weights directly from device memory into a 64x64 tile.
// Dispatched as a 1D N-grouped L2-swizzled grid of ceil(n / 64) * ceil(m / 64)
// threadgroups of 128 threads.
kernel void mm_bf16(device const bfloat *w [[buffer(0)]], device const float *x [[buffer(2)]],
                    device float *y [[buffer(3)]], constant MM &p [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat xs[MM_BF16_TILE_M * MM_BF16_TILE_K];
  constexpr auto desc = matmul2d_descriptor(
      MM_BF16_TILE_M, MM_BF16_TILE_N, MM_BF16_TILE_K, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  uint tiles_m = (p.m + MM_BF16_TILE_M - 1u) / MM_BF16_TILE_M;
  uint tiles_n = (p.n + MM_BF16_TILE_N - 1u) / MM_BF16_TILE_N;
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
      (device bfloat *)w, dextents<int32_t, 2>(p.k, p.n));
  auto c = op.get_destination_cooperative_tensor<decltype(tx), decltype(tw.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0;

  X8 xc = x_load(x, m0, p.m, p.lda, 0, t);
  for (uint k0 = 0; k0 < p.k; k0 += MM_BF16_TILE_K) {
    x_store(xs, xc, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + MM_BF16_TILE_K < p.k) xc = x_load(x, m0, p.m, p.lda, k0 + MM_BF16_TILE_K, t);
    auto wb = tw.slice(k0, n0);
    op.run(tx, wb, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint col = n0 + at[0], row = m0 + at[1];
      if (row < p.m && col < p.n) y[(ulong)row * p.ldy + col] = p.round ? bf(c[i]) : c[i];
    }
}

// Routed experts over many tokens. The (token, expert) pairs are grouped by
// expert; a tile is up to 32 consecutive pairs of one expert. Pair q
// belongs to token row ptok[q] with routing weight pw[q].
struct MoeTile { device const uchar *p[3]; uint start, count; };  // p as in Expert

// An expert's MXFP4 matrix, n rows of k (E2M1 codes, two per byte, low
// nibble first; one UE8M0 scale per 32), as the matrix units read it from
// the slot.
using Mxfp4 = tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;
inline Mxfp4 mxfp4(device const uchar *w, device const uchar *s, int k, int n) {
  return Mxfp4((device uchar *)w, dextents<int32_t, 2>(k, n),
               tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>((device uchar *)s));
}

// E4M3's activation-scale floor gives a smallest step of 2^-31. Scaling by
// 2^7 makes that step an FP16 subnormal exactly; values up to 511.75 fit.
// The model checks its FFN norm bound at load, and SwiGLU is bounded by 150.
// Matrix outputs are scaled back before the reference's BF16 rounding.
kernel void gather_mxfp4(device const float4 *x [[buffer(0)]], device const int *ptok [[buffer(1)]],
                          device half4 *out [[buffer(2)]],
                          uint2 i [[thread_position_in_grid]]) {
  out[i.y * 1280 + i.x] = half4(x[ptok[i.y] * 1280 + i.x] * 128.0f);
}
kernel void act_quant_mxfp4(device const float *x [[buffer(0)]], device half *out [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
  out[i] = half(fp8_act(x[i]) * 128.0f);
}

// The matrix units read the MXFP4 weights from the slot and the pairs' rows
// of x or h as half values multiplied by 128, in pair order.
// Each simdgroup runs its own products of the tile's pairs (32 rows, padded
// by 64 for the last tile) with 32 columns, in K steps of 128.
#define MOE_K 128
constexpr constant auto moe_desc = matmul2d_descriptor(32, 32, MOE_K, false, true, false,
                                                       matmul2d_descriptor::mode::multiply_accumulate);
#define MOE_SETUP(K)                                                                                       \
  matmul2d<moe_desc, execution_simdgroups<1>> op;                                                          \
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tx((device half *)xh, dextents<int32_t, 2>(K, npairs + 64)); \
  MoeTile tl = tiles[tg.x];

// h[q] = weight_q silu(min(w1 x, 10)) clamp(w3 x, -10, 10). A threadgroup
// takes 64 columns: simdgroups 0 and 1 those of w1, 2 and 3 those of w3,
// whose sums meet w1's through threadgroup memory.
kernel void moe_up_m(device const MoeTile *tiles [[buffer(0)]], device const half *xh [[buffer(1)]],
                     device const float *pw [[buffer(2)]], device float *h [[buffer(3)]],
                     constant uint &npairs [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint K = 5120, W = K / 2 * 2304, S = K / 32 * 2304;
  MOE_SETUP(K)
  bool three = sg >= 2;
  uint j = sg & 1, n0 = tg.y * 64 + 32 * j;
  Mxfp4 w = mxfp4(tl.p[0] + (three ? 2 * W : 0), tl.p[1] + (three ? 2 * S : 0), K, 2304);
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(w.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0;
  for (uint k0 = 0; k0 < K; k0 += MOE_K) {
    auto x = tx.slice(k0, tl.start);
    auto b = w.slice(k0, n0);
    op.run(x, b, c);
  }
  threadgroup float acc[2][32 * 32];  // w3's sums: pair r's column c at 32 r + c
  tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> ta(acc[j], extents<int32_t, 32, 32>());
  if (three) c.store(ta);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!three)
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) {
        auto at = c.get_multidimensional_index(i);
        uint col = at[0], r = at[1];
        if (r < tl.count) {
          uint q = tl.start + r;
          float g = min(bf(c[i] * 0x1p-7f), 10.0f), u = clamp(bf(acc[j][32 * r + col] * 0x1p-7f), -10.0f, 10.0f);
          h[q * 2304 + n0 + col] = bf(g / (1.0f + exp(-g)) * u * pw[q]);
        }
      }
}

// Fused moe_up_m + act_quant_mxfp4: writes FP8-quantized SwiGLU activations
// scaled by 128 directly as half into hh, eliminating the FP32 MH buffer and
// separate act_quant_mxfp4 pass. Bit-exact with moe_up_m + act_quant_mxfp4.
kernel void moe_up_m_q(device const MoeTile *tiles [[buffer(0)]], device const half *xh [[buffer(1)]],
                       device const float *pw [[buffer(2)]], device half *hh [[buffer(3)]],
                       constant uint &npairs [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint K = 5120, W = K / 2 * 2304, S = K / 32 * 2304;
  MOE_SETUP(K)
  bool three = sg >= 2;
  uint j = sg & 1, n0 = tg.y * 64 + 32 * j;
  Mxfp4 w = mxfp4(tl.p[0] + (three ? 2 * W : 0), tl.p[1] + (three ? 2 * S : 0), K, 2304);
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(w.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0;
  for (uint k0 = 0; k0 < K; k0 += MOE_K) {
    auto x = tx.slice(k0, tl.start);
    auto b = w.slice(k0, n0);
    op.run(x, b, c);
  }
  threadgroup float acc[2][32 * 32];
  tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> ta(acc[j], extents<int32_t, 32, 32>());
  if (three) c.store(ta);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!three)
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) {
        auto at = c.get_multidimensional_index(i);
        uint col = at[0], r = at[1];
        if (r < tl.count) {
          uint q = tl.start + r;
          float g = min(bf(c[i] * 0x1p-7f), 10.0f), u = clamp(bf(acc[j][32 * r + col] * 0x1p-7f), -10.0f, 10.0f);
          acc[j][32 * r + col] = bf(g / (1.0f + exp(-g)) * u * pw[q]);
        }
      }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint blk = sg; blk < tl.count * 2u; blk += 4u) {
    uint r = blk >> 1, b = blk & 1u;
    uint q = tl.start + r;
    float v = acc[b][32u * r + lane];
    hh[(ulong)q * 2304u + tg.y * 64u + b * 32u + lane] = half(fp8_act(v) * 128.0f);
  }
}

// y[q] = bf16(w2 h[q]) for the quantized h. A threadgroup takes 128
// columns, 32 per simdgroup.
kernel void moe_down_m(device const MoeTile *tiles [[buffer(0)]], device const half *xh [[buffer(1)]],
                       device float *y [[buffer(2)]], constant uint &npairs [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint K = 2304, W = 5120 * 2304 / 2, S = 5120 * 2304 / 32;
  MOE_SETUP(K)
  uint n0 = tg.y * 128 + 32 * sg;
  Mxfp4 w2 = mxfp4(tl.p[0] + W, tl.p[1] + S, K, 5120);
  auto c = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(w2.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) c[i] = 0;
  for (uint k0 = 0; k0 < K; k0 += MOE_K) {
    auto x = tx.slice(k0, tl.start);
    auto b = w2.slice(k0, n0);
    op.run(x, b, c);
  }
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto at = c.get_multidimensional_index(i);
      uint r = at[1];
      if (r < tl.count) y[(tl.start + r) * 5120 + n0 + at[0]] = bf(c[i] * 0x1p-7f);
    }
}

// Token row r: y = bf16(sum of its experts' outputs in expert order + shared),
// then hc_post into the four streams. tp[r] lists its pairs in expert order.
kernel void moe_combine(device const float *y [[buffer(0)]], device const int *tp [[buffer(1)]],
                        device const float *shared_out [[buffer(2)]], device const float *mix [[buffer(3)]],
                        device const bfloat *res [[buffer(4)]], device bfloat *out [[buffer(5)]],
                        uint2 i [[thread_position_in_grid]]) {
  uint d = i.x, r = i.y;
  float v = 0;
  for (uint k = 0; k < 6; k++) v += y[tp[r * 6 + k] * 5120 + d];
  v = bf(v + shared_out[r * 5120 + d]);
  mix += r * 24, res += r * 20480, out += r * 20480;
  for (uint k = 0; k < 4; k++) {
    float o = mix[4 + k] * v;
    for (uint j = 0; j < 4; j++) o += mix[8 + 4 * j + k] * res[j * 5120 + d];
    out[k * 5120 + d] = bfloat(bf(o));
  }
}
