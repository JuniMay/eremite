// ---- routed experts in GGUF codes (--experts) ----
//
// The rows of an expert's w1, w3 and w2 in one of llama.cpp's codes, blocks
// of 256 values in sub-blocks of 32, decoded as llama.cpp's dequantize_row_*
// do (ggml-quants.c; MIT License, see gguf_grids.metal). A row of 5120 is 20
// blocks, one of 2304 is 9. An Expert's p[0], p[1], p[2] are its w1, w3 and
// w2. A kernel builds its code's tables in threadgroup memory first, as
// llama.cpp's Metal kernels copy theirs: the lanes look up different entries.

struct block_q2_K { uchar scales[16]; uchar qs[64]; half d, dmin; };
struct block_iq2_xxs { half d; ushort qs[32]; };
struct block_iq2_xs { half d; ushort qs[32]; uchar scales[8]; };
struct block_iq2_s { half d; uchar qs[64]; uchar qh[8]; uchar scales[8]; };
struct block_iq3_xxs { half d; uchar qs[96]; };
struct block_iq3_s { half d; uchar qs[64]; uchar qh[8]; uchar signs[32]; uchar scales[4]; };
struct block_iq1_s { half d; uchar qs[32]; ushort qh[8]; };
struct block_iq1_m { uchar qs[32]; uchar qh[16]; uchar scales[8]; };
struct block_mxfp4 { uchar raw[136]; };

// The tables. The IQ2 and IQ3 grids hold each value as half, and the eight
// signs of a sign index are half sign bits, to XOR onto eight values. IQ1_S
// and IQ1_M keep llama.cpp's grid of nibbles; Q2_K has no table.
template <typename B> struct Code { enum { tab = 1 }; };  // uint4 entries
template <> struct Code<block_iq2_xxs> { enum { tab = 256 + 128 }; };
template <> struct Code<block_iq2_xs> { enum { tab = 512 + 128 }; };
template <> struct Code<block_iq2_s> { enum { tab = 1024 + 256 }; };
template <> struct Code<block_iq3_xxs> { enum { tab = 128 + 128 }; };
template <> struct Code<block_iq3_s> { enum { tab = 128 }; };
template <> struct Code<block_iq1_s> { enum { tab = 512 }; };
template <> struct Code<block_iq1_m> { enum { tab = 512 }; };
typedef threadgroup const uint4 *Tab;
inline uint4 half_bytes(ulong g) {  // eight bytes as halves
  uint4 h;
  for (uint c = 0; c < 4; c++) h[c] = as_type<uint>(half2(float((g >> 16 * c) & 255), float((g >> (16 * c + 8)) & 255)));
  return h;
}
inline uint4 sign_bits(uint s) {  // eight sign bits as half sign bits
  uint4 m;
  for (uint c = 0; c < 4; c++) m[c] = ((s >> 2 * c) & 1) << 15 | ((s >> (2 * c + 1)) & 1) << 31;
  return m;
}
template <typename B> void tables(threadgroup uint4 *tab, uint t, uint nt);
template <> void tables<block_q2_K>(threadgroup uint4 *tab, uint t, uint nt) {}
template <> void tables<block_iq2_xxs>(threadgroup uint4 *tab, uint t, uint nt) {
  for (uint i = t; i < 256; i += nt) tab[i] = half_bytes(iq2xxs_grid[i]);
  for (uint i = t; i < 128; i += nt) tab[256 + i] = sign_bits(ksigns_iq2xs[i]);
}
template <> void tables<block_iq2_xs>(threadgroup uint4 *tab, uint t, uint nt) {
  for (uint i = t; i < 512; i += nt) tab[i] = half_bytes(iq2xs_grid[i]);
  for (uint i = t; i < 128; i += nt) tab[512 + i] = sign_bits(ksigns_iq2xs[i]);
}
template <> void tables<block_iq2_s>(threadgroup uint4 *tab, uint t, uint nt) {
  for (uint i = t; i < 1024; i += nt) tab[i] = half_bytes(iq2s_grid[i]);
  for (uint i = t; i < 256; i += nt) tab[1024 + i] = sign_bits(i);
}
template <> void tables<block_iq3_xxs>(threadgroup uint4 *tab, uint t, uint nt) {
  for (uint i = t; i < 256; i += nt) ((threadgroup uint2 *)tab)[i] = half_bytes(iq3xxs_grid[i]).xy;
  for (uint i = t; i < 128; i += nt) tab[128 + i] = sign_bits(ksigns_iq2xs[i]);
}
template <> void tables<block_iq3_s>(threadgroup uint4 *tab, uint t, uint nt) {
  for (uint i = t; i < 512; i += nt) ((threadgroup uint *)tab)[i] = iq3s_grid[i];
}
template <> void tables<block_iq1_s>(threadgroup uint4 *tab, uint t, uint nt) {
  for (uint i = t; i < 2048; i += nt) ((threadgroup uint *)tab)[i] = iq1s_grid_gpu[i];
}
template <> void tables<block_iq1_m>(threadgroup uint4 *tab, uint t, uint nt) { tables<block_iq1_s>(tab, t, nt); }
template <> void tables<block_mxfp4>(threadgroup uint4 *tab, uint t, uint nt) {}

// Sub-block ib (32 values) of block b: v[0..7] receive its values, four per
// float4, so that the dot product and the threadgroup tiles share them. A
// value is a table's half times the scale, or a small code times its scale
// and offset; both products are exact in FP32, as are llama.cpp's.
inline float4 half4x(uint2 w) { return float4(as_type<half4>(w)); }
// Four codes of up to 4 bits in the bytes of g from bit `at`, as half
// subnormals: the codes times 2^-24, exactly.
inline float4 sub4(uint g, uint at, uint mask) {
  half2 a = as_type<half2>((g >> at) & mask), b = as_type<half2>((g >> (at + 8)) & mask);
  return float4(a.x, b.x, a.y, b.y);
}
inline void dq32(device const block_iq2_xxs *b, uint ib, Tab tab, thread float4 *v) {
  device const ushort *q = b->qs + 4 * ib;
  uint g = q[0] | uint(q[1]) << 16, s = q[2] | uint(q[3]) << 16;
  float db = float(b->d) * (0.5f + (s >> 28)) * 0.25f;
  for (uint l = 0; l < 4; l++) {
    uint4 w = tab[(g >> 8 * l) & 255] ^ tab[256 + ((s >> 7 * l) & 127)];
    v[2 * l] = half4x(w.xy) * db, v[2 * l + 1] = half4x(w.zw) * db;
  }
}
inline void dq32(device const block_iq2_xs *b, uint ib, Tab tab, thread float4 *v) {
  uint sc = b->scales[ib];
  float d = float(b->d) * 0.25f, db[2] = {d * (0.5f + (sc & 15)), d * (0.5f + (sc >> 4))};
  for (uint l = 0; l < 4; l++) {
    uint q = b->qs[4 * ib + l];
    uint4 w = tab[q & 511] ^ tab[512 + (q >> 9)];
    v[2 * l] = half4x(w.xy) * db[l / 2], v[2 * l + 1] = half4x(w.zw) * db[l / 2];
  }
}
inline void dq32(device const block_iq2_s *b, uint ib, Tab tab, thread float4 *v) {
  device const ushort *q = (device const ushort *)(b->qs + 4 * ib), *p = (device const ushort *)(b->qs + 32 + 4 * ib);
  uint g = q[0] | uint(q[1]) << 16, sg = p[0] | uint(p[1]) << 16, sc = b->scales[ib], qh = b->qh[ib];
  float d = float(b->d) * 0.25f, db[2] = {d * (0.5f + (sc & 15)), d * (0.5f + (sc >> 4))};
  for (uint l = 0; l < 4; l++) {
    uint4 w = tab[((g >> 8 * l) & 255) | ((qh << (8 - 2 * l)) & 0x300)] ^ tab[1024 + ((sg >> 8 * l) & 255)];
    v[2 * l] = half4x(w.xy) * db[l / 2], v[2 * l + 1] = half4x(w.zw) * db[l / 2];
  }
}
inline void dq32(device const block_iq3_xxs *b, uint ib, Tab tab, thread float4 *v) {
  device const ushort *q = (device const ushort *)(b->qs + 8 * ib), *p = (device const ushort *)(b->qs + 64 + 4 * ib);
  uint g[2] = {q[0] | uint(q[1]) << 16, q[2] | uint(q[3]) << 16}, s = p[0] | uint(p[1]) << 16;
  float db = float(b->d) * (0.5f + (s >> 28)) * 0.5f;
  threadgroup const uint2 *grid = (threadgroup const uint2 *)tab;
  for (uint l = 0; l < 4; l++) {
    uint k = g[l / 2] >> 16 * (l & 1);
    uint4 w = uint4(grid[k & 255], grid[(k >> 8) & 255]) ^ tab[128 + ((s >> 7 * l) & 127)];
    v[2 * l] = half4x(w.xy) * db, v[2 * l + 1] = half4x(w.zw) * db;
  }
}
inline void dq32(device const block_iq1_s *b, uint ib, Tab tab, thread float4 *v) {
  device const ushort *q = (device const ushort *)(b->qs + 4 * ib);
  uint qs = q[0] | uint(q[1]) << 16, qh = b->qh[ib];
  float dl = float(b->d) * (2 * ((qh >> 12) & 7) + 1), dl24 = dl * 0x1p24f;
  float ml = dl * (qh & 0x8000 ? -1.125f : -0.875f);
  threadgroup const uint *grid = (threadgroup const uint *)tab;
  for (uint l = 0; l < 4; l++) {  // grid nibbles: values 0..3 low, 4..7 high, each value + 1
    uint g = grid[((qs >> 8 * l) & 255) | (((qh >> 3 * l) & 7) << 8)];
    v[2 * l] = sub4(g, 0, 0x000f000fu) * dl24 + ml;
    v[2 * l + 1] = sub4(g, 4, 0x000f000fu) * dl24 + ml;
  }
}
// IQ1_M has no scale field: the FP16 scale is the top nibbles of the four
// scale words, whose low 12 bits hold the 3-bit scales of each 16 values.
// Each 8 values take a nibble of qh: index bits 8 to 10, then the offset's sign.
inline void dq32(device const block_iq1_m *b, uint ib, Tab tab, thread float4 *v) {
  ushort4 sc = *(device const ushort4 *)b->scales;
  uint qs = *(device const uint *)(b->qs + 4 * ib);
  uint qh = ((device const ushort *)b->qh)[ib];
  half d = as_type<half>(ushort((sc.x >> 12) | ((sc.y >> 8) & 0x00f0) | ((sc.z >> 4) & 0x0f00) | (sc.w & 0xf000)));
  uint sw = (ib < 2 ? sc.x : ib < 4 ? sc.y : ib < 6 ? sc.z : sc.w) >> 6 * (ib & 1);
  float df = float(d);
  float dl[2] = {df * (2 * (sw & 7) + 1), df * (2 * ((sw >> 3) & 7) + 1)};
  threadgroup const uint *grid = (threadgroup const uint *)tab;
  for (uint l = 0; l < 4; l++) {
    uint h = qh >> 4 * l, g = grid[((qs >> 8 * l) & 255) | ((h & 7) << 8)];
    float dlv = dl[l / 2];
    float ml = dlv * (h & 8 ? -1.125f : -0.875f);
    v[2 * l] = sub4(g, 0, 0x000f000fu) * (dlv * 0x1p24f) + ml;
    v[2 * l + 1] = sub4(g, 4, 0x000f000fu) * (dlv * 0x1p24f) + ml;
  }
}
inline void dq32(device const block_q2_K *b, uint ib, Tab tab, thread float4 *v) {
  uint n = ib / 4, j = ib % 4;
  float d = float(b->d), m = float(b->dmin);
  device const uint *qs = (device const uint *)(b->qs + 32 * n);
  for (uint h = 0; h < 2; h++) {
    uint sc = b->scales[8 * n + 2 * j + h];
    float dl = d * (sc & 15), ml = m * (sc >> 4);
    for (uint i = 0; i < 4; i++) v[4 * h + i] = sub4(qs[4 * h + i], 2 * j, 0x00030003u) * (dl * 0x1p24f) - ml;
  }
}
// Four IQ3_S grid bytes with the low four sign bits applied.
inline float4 iq3s4(uint w, uint signs) {
  float4 v = float4(as_type<uchar4>(w));
  return select(v, -v, bool4((uint4(signs) >> uint4(0, 1, 2, 3)) & 1u));
}
// Decode sub-block ib (32 values) of an IQ3_S 256-value block.
inline void dq32(device const block_iq3_s *b, uint ib, Tab tab, thread float4 *v) {
  device const uchar *qs = b->qs + 8 * ib;
  uint qh = b->qh[ib];
  uint sc = b->scales[ib / 2];
  float db = float(b->d) * (1.0f + 2.0f * float((sc >> (4 * (ib & 1))) & 15u));
  threadgroup const uint *grid = (threadgroup const uint *)tab;
  device const uchar *signs = b->signs + 4 * ib;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint i1 = uint(qs[2 * l]) | ((qh << (8 - 2 * l)) & 256u);
    uint i2 = uint(qs[2 * l + 1]) | ((qh << (7 - 2 * l)) & 256u);
    uint s = signs[l];
    v[2 * l] = iq3s4(grid[i1], s) * db;
    v[2 * l + 1] = iq3s4(grid[i2], s >> 4) * db;
  }
}
// Read four bytes as one little-endian 32-bit MXFP4 code word.
inline uint mxfp4_word(device const uchar *p) {
  return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}
// Apply an MXFP4 block scale to four decoded E2M1 values.
inline float4 mxfp4_four(half2 lo, half2 hi, float scale) {
  float2 l = float2(lo), h = float2(hi);
  return (float4(l.x, h.x, l.y, h.y) * 16384.0f) * scale;
}
// Decode the low and high nibbles of an MXFP4 code word.
inline float4 mxfp4_low(uint u, float scale) {
  return mxfp4_four(e2m1x2(u), e2m1x2(u >> 8), scale);
}
inline float4 mxfp4_high(uint u, float scale) {
  return mxfp4_four(e2m1x2(u >> 4), e2m1x2(u >> 12), scale);
}
// Decode sub-block ib (32 values) of eight stored MXFP4 blocks.
inline void dq32(device const block_mxfp4 *b, uint ib, Tab tab, thread float4 *v) {
  (void)tab;
  device const uchar *p = b->raw + 17 * ib;
  float scale = p[0] == 0 ? as_type<float>(0x00400000u) : e8m0(p[0]);
#pragma unroll
  for (uint w = 0; w < 4; w++) {
    uint u = mxfp4_word(p + 1 + 4 * w);
    v[w] = mxfp4_low(u, scale);
    v[4 + w] = mxfp4_high(u, scale);
  }
}
// The prefill tiles leave a code 12 KB of tables: there, IQ2_S keeps its
// grid in bytes (block_iq2_s_b) and applies its explicit signs to them.
struct block_iq2_s_b { half d; uchar qs[64]; uchar qh[8]; uchar scales[8]; };
template <> struct Code<block_iq2_s_b> { enum { tab = 512 }; };
template <> void tables<block_iq2_s_b>(threadgroup uint4 *tab, uint t, uint nt) {
  for (uint i = t; i < 2048; i += nt) ((threadgroup uint *)tab)[i] = ((constant uint *)iq2s_grid)[i];
}
inline void dq32(device const block_iq2_s_b *b, uint ib, Tab tab, thread float4 *v) {
  uint sc = b->scales[ib], qh = b->qh[ib];
  float d = float(b->d) * 0.25f, db[2] = {d * (0.5f + (sc & 15)), d * (0.5f + (sc >> 4))};
  threadgroup const uint *grid = (threadgroup const uint *)tab;
  for (uint l = 0; l < 4; l++) {
    uint k = b->qs[4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300), sg = b->qs[32 + 4 * ib + l];
    float4 lo = float4(as_type<uchar4>(grid[2 * k])), hi = float4(as_type<uchar4>(grid[2 * k + 1]));
    v[2 * l] = select(lo, -lo, bool4((uint4(sg) >> uint4(0, 1, 2, 3)) & 1u)) * db[l / 2];
    v[2 * l + 1] = select(hi, -hi, bool4((uint4(sg) >> uint4(4, 5, 6, 7)) & 1u)) * db[l / 2];
  }
}
template <typename B> struct Tiled { typedef B type; };
template <> struct Tiled<block_iq2_s> { typedef block_iq2_s_b type; };

// Streaming dot product of sub-block ib against 8 float4 inputs without
// materializing all 32 dequantized floats in registers simultaneously.
inline float dq32_dot(device const block_iq2_xxs *b, uint ib, Tab tab, thread const float4 *xc) {
  device const ushort *q = b->qs + 4 * ib;
  uint g = q[0] | uint(q[1]) << 16, s = q[2] | uint(q[3]) << 16;
  float db = float(b->d) * (0.5f + (s >> 28)) * 0.25f, acc = 0;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint4 w = tab[(g >> 8 * l) & 255] ^ tab[256 + ((s >> 7 * l) & 127)];
    acc += dot(half4x(w.xy) * db, xc[2 * l]);
    acc += dot(half4x(w.zw) * db, xc[2 * l + 1]);
  }
  return acc;
}
inline float dq32_dot(device const block_iq2_xs *b, uint ib, Tab tab, thread const float4 *xc) {
  uint sc = b->scales[ib];
  float d = float(b->d) * 0.25f, db0 = d * (0.5f + (sc & 15)), db1 = d * (0.5f + (sc >> 4)), acc = 0;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint q = b->qs[4 * ib + l];
    uint4 w = tab[q & 511] ^ tab[512 + (q >> 9)];
    float db = l < 2 ? db0 : db1;
    acc += dot(half4x(w.xy) * db, xc[2 * l]);
    acc += dot(half4x(w.zw) * db, xc[2 * l + 1]);
  }
  return acc;
}
inline float dq32_dot(device const block_iq2_s *b, uint ib, Tab tab, thread const float4 *xc) {
  device const ushort *q = (device const ushort *)(b->qs + 4 * ib), *p = (device const ushort *)(b->qs + 32 + 4 * ib);
  uint g = q[0] | uint(q[1]) << 16, sg = p[0] | uint(p[1]) << 16, sc = b->scales[ib], qh = b->qh[ib];
  float d = float(b->d) * 0.25f, db0 = d * (0.5f + (sc & 15)), db1 = d * (0.5f + (sc >> 4)), acc = 0;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint4 w = tab[((g >> 8 * l) & 255) | ((qh << (8 - 2 * l)) & 0x300)] ^ tab[1024 + ((sg >> 8 * l) & 255)];
    float db = l < 2 ? db0 : db1;
    acc += dot(half4x(w.xy) * db, xc[2 * l]);
    acc += dot(half4x(w.zw) * db, xc[2 * l + 1]);
  }
  return acc;
}
inline float dq32_dot(device const block_iq3_xxs *b, uint ib, Tab tab, thread const float4 *xc) {
  device const ushort *q = (device const ushort *)(b->qs + 8 * ib), *p = (device const ushort *)(b->qs + 64 + 4 * ib);
  uint g0 = q[0] | uint(q[1]) << 16, g1 = q[2] | uint(q[3]) << 16, s = p[0] | uint(p[1]) << 16;
  float db = float(b->d) * (0.5f + (s >> 28)) * 0.5f, acc = 0;
  threadgroup const uint2 *grid = (threadgroup const uint2 *)tab;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint k = (l < 2 ? g0 : g1) >> 16 * (l & 1);
    uint4 w = uint4(grid[k & 255], grid[(k >> 8) & 255]) ^ tab[128 + ((s >> 7 * l) & 127)];
    acc += dot(half4x(w.xy) * db, xc[2 * l]);
    acc += dot(half4x(w.zw) * db, xc[2 * l + 1]);
  }
  return acc;
}
inline float dq32_dot(device const block_iq1_s *b, uint ib, Tab tab, thread const float4 *xc) {
  device const ushort *q = (device const ushort *)(b->qs + 4 * ib);
  uint qs = q[0] | uint(q[1]) << 16, qh = b->qh[ib];
  float dl = float(b->d) * (2 * ((qh >> 12) & 7) + 1), dl24 = dl * 0x1p24f;
  float ml = dl * (qh & 0x8000 ? -1.125f : -0.875f), acc = 0;
  threadgroup const uint *grid = (threadgroup const uint *)tab;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint g = grid[((qs >> 8 * l) & 255) | (((qh >> 3 * l) & 7) << 8)];
    acc += dot(sub4(g, 0, 0x000f000fu) * dl24 + ml, xc[2 * l]);
    acc += dot(sub4(g, 4, 0x000f000fu) * dl24 + ml, xc[2 * l + 1]);
  }
  return acc;
}
inline float dq32_dot(device const block_iq1_m *b, uint ib, Tab tab, thread const float4 *xc) {
  ushort4 sc = *(device const ushort4 *)b->scales;
  uint qs = *(device const uint *)(b->qs + 4 * ib);
  uint qh = ((device const ushort *)b->qh)[ib];
  half d = as_type<half>(ushort((sc.x >> 12) | ((sc.y >> 8) & 0x00f0) | ((sc.z >> 4) & 0x0f00) | (sc.w & 0xf000)));
  uint sw = (ib < 2 ? sc.x : ib < 4 ? sc.y : ib < 6 ? sc.z : sc.w) >> 6 * (ib & 1);
  float df = float(d);
  float dl0 = df * (2 * (sw & 7) + 1), dl1 = df * (2 * ((sw >> 3) & 7) + 1);
  float dl0_24 = dl0 * 0x1p24f, dl1_24 = dl1 * 0x1p24f, acc = 0;
  threadgroup const uint *grid = (threadgroup const uint *)tab;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint h = qh >> 4 * l, g = grid[((qs >> 8 * l) & 255) | ((h & 7) << 8)];
    float dl = l < 2 ? dl0 : dl1;
    float dl24 = l < 2 ? dl0_24 : dl1_24;
    float ml = dl * (h & 8 ? -1.125f : -0.875f);
    acc += dot(sub4(g, 0, 0x000f000fu) * dl24 + ml, xc[2 * l]);
    acc += dot(sub4(g, 4, 0x000f000fu) * dl24 + ml, xc[2 * l + 1]);
  }
  return acc;
}
inline float dq32_dot(device const block_q2_K *b, uint ib, Tab tab, thread const float4 *xc) {
  (void)tab;
  uint n = ib / 4, j = ib % 4;
  float d = float(b->d), m = float(b->dmin), acc = 0;
  device const uint *qs = (device const uint *)(b->qs + 32 * n);
#pragma unroll
  for (uint h = 0; h < 2; h++) {
    uint sc = b->scales[8 * n + 2 * j + h];
    float dl24 = (d * (sc & 15)) * 0x1p24f, ml = m * (sc >> 4);
#pragma unroll
    for (uint i = 0; i < 4; i++)
      acc += dot(sub4(qs[4 * h + i], 2 * j, 0x00030003u) * dl24 - ml, xc[4 * h + i]);
  }
  return acc;
}

// Dot sub-block ib of an IQ3_S block against eight input vectors.
inline float dq32_dot(device const block_iq3_s *b, uint ib, Tab tab, thread const float4 *xc) {
  device const uchar *qs = b->qs + 8 * ib;
  uint qh = b->qh[ib];
  uint sc = b->scales[ib / 2];
  float db = float(b->d) * (1.0f + 2.0f * float((sc >> (4 * (ib & 1))) & 15u));
  threadgroup const uint *grid = (threadgroup const uint *)tab;
  device const uchar *signs = b->signs + 4 * ib;
  float acc = 0;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint i1 = uint(qs[2 * l]) | ((qh << (8 - 2 * l)) & 256u);
    uint i2 = uint(qs[2 * l + 1]) | ((qh << (7 - 2 * l)) & 256u);
    uint s = signs[l];
    acc += dot(iq3s4(grid[i1], s) * db, xc[2 * l]);
    acc += dot(iq3s4(grid[i2], s >> 4) * db, xc[2 * l + 1]);
  }
  return acc;
}
// Dot sub-block ib of a GGUF MXFP4 block against eight input vectors.
inline float dq32_dot(device const block_mxfp4 *b, uint ib, Tab tab, thread const float4 *xc) {
  (void)tab;
  device const uchar *p = b->raw + 17 * ib;
  float scale = p[0] == 0 ? as_type<float>(0x00400000u) : e8m0(p[0]);
  uint u0 = mxfp4_word(p + 1), u1 = mxfp4_word(p + 5);
  uint u2 = mxfp4_word(p + 9), u3 = mxfp4_word(p + 13);
  float acc = 0;
  acc += dot(mxfp4_low(u0, scale), xc[0]);
  acc += dot(mxfp4_low(u1, scale), xc[1]);
  acc += dot(mxfp4_low(u2, scale), xc[2]);
  acc += dot(mxfp4_low(u3, scale), xc[3]);
  acc += dot(mxfp4_high(u0, scale), xc[4]);
  acc += dot(mxfp4_high(u1, scale), xc[5]);
  acc += dot(mxfp4_high(u2, scale), xc[6]);
  acc += dot(mxfp4_high(u3, scale), xc[7]);
  return acc;
}
// Decoding, as moe_up: a threadgroup takes 32 rows of an expert's w1 and w3,
// a simdgroup 4 of them, its lanes every 32nd sub-block.
template <typename B>
kernel void gg_up(constant Expert *ex [[buffer(0)]], device const float *x [[buffer(1)]], device float *h [[buffer(2)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 tab[Code<B>::tab];
  threadgroup float block[32];
  if (!ex[tg.y].p[0]) return;  // a null entry (see resolve)
  if (Code<B>::tab > 1) {
    tables<B>(tab, t, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint row = (tg.x * 8 + sg) * 4, e = tg.y;
  constexpr uint NB = 5120 / 256;
  device const B *w1 = (device const B *)ex[e].p[0] + row * NB, *w3 = (device const B *)ex[e].p[1] + row * NB;
  device const float4 *xv = (device const float4 *)x;
  float4 a = 0, b = 0;
  for (uint c = lane; c < NB * 8; c += 32) {
    float4 xc[8];
    for (uint i = 0; i < 8; i++) xc[i] = xv[8 * c + i];
    for (uint r = 0; r < 4; r++) {
      a[r] += dq32_dot(w1 + r * NB + c / 8, c % 8, tab, xc);
      b[r] += dq32_dot(w3 + r * NB + c / 8, c % 8, tab, xc);
    }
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

// Decoding, as moe_down: 8 rows of w2 per threadgroup, simdgroup q n + e
// rows 4 q to 4 q + 3 (q = 0, 1) of expert e. Lane l sums sub-blocks l and
// l + 32 of each row, then sub-block 64 + l: those last 8 of the 4 rows are
// decoded one per lane, row r's by lane 8 r + l. With pm, each expert with an
// entry writes its part to parts instead (see moe_parts).
template <typename B>
kernel void gg_down(constant Expert *ex [[buffer(0)]], device const float *h [[buffer(1)]],
                    device const float *shared_out [[buffer(2)]], device const float *mix [[buffer(3)]],
                    device const bfloat *res [[buffer(4)]], device bfloat *out [[buffer(5)]],
                    constant uint &n [[buffer(6)]], constant uint &pm [[buffer(7)]], device float *parts [[buffer(8)]],
                    uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 tab[Code<B>::tab];
  threadgroup float4 part[2][8];
  if (!pm && !ex[0].p[0]) return;  // null entries (see resolve)
  if (Code<B>::tab > 1) {
    tables<B>(tab, t, 64 * n);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint q = sg / n, e = sg % n;
  if (pm && !ex[e].p[0]) return;
  constexpr uint NB = 2304 / 256;
  device const B *w2 = (device const B *)ex[e].p[2] + (tg * 8 + q * 4) * NB;
  device const float4 *hv = (device const float4 *)(h + e * 2304);
  float4 a = 0, hc[8];
  for (uint c = lane; c < 64; c += 32) {
    for (uint i = 0; i < 8; i++) hc[i] = hv[8 * c + i];
    for (uint r = 0; r < 4; r++)
      a[r] += dq32_dot(w2 + r * NB + c / 8, c % 8, tab, hc);
  }
  uint c = 64 + lane % 8;
  for (uint i = 0; i < 8; i++) hc[i] = hv[8 * c + i];
  float s = dq32_dot(w2 + lane / 8 * NB + c / 8, c % 8, tab, hc);
  for (uint r = 0; r < 4; r++) {
    float o = simd_shuffle(s, 8 * r + lane % 8);
    if (lane < 8) a[r] += o;
  }
  a = float4(bf(simd_sum(a.x)), bf(simd_sum(a.y)), bf(simd_sum(a.z)), bf(simd_sum(a.w)));
  if (pm) {
    if (lane == 0)
      for (uint r = 0; r < 4; r++) parts[(tg * 8 + q * 4 + r) * 8 + e] = a[r];
    return;
  }
  if (lane == 0) part[q][e] = a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < 8) {
    uint i = tg * 8 + lane;
    float y = 0;
    for (uint e = 0; e < n; e++) y += part[lane / 4][e][lane % 4];
    float v0 = bf(y + shared_out[i]);
    for (uint k = 0; k < 4; k++) {
      float v = mix[4 + k] * v0;
      for (uint j = 0; j < 4; j++) v += mix[8 + 4 * j + k] * res[j * 5120 + i];
      out[k * 5120 + i] = bfloat(bf(v));
    }
  }
}

// Many tokens, as moe_up_m and moe_down_m, on the matrix units (128 threads).
// A threadgroup takes up to 64 pairs of one expert (a MoeTile), so that the
// weights it decodes into threadgroup memory as half, a K step of 64 at a
// time, serve all of them; the matrix units read the pairs' rows of x or h
// as half from device memory, in pair order (gg_gather). On
// this GPU the products and the decoding take turns rather than overlap, so
// the kernels save work: no staging of x, one decoding per 64 pairs, and the
// next K step's codes loaded and decoded while the products of this one are
// issued. The rows of x or h are padded by 64 for the last group's products.
// The up projection multiplies 16 pairs at a time with 64 columns of w1 and
// the same 64 of w3 (16 x 128); the down projection 32 pairs with 128
// columns of w2.

// A thread's share of a K step's 128 x 64 weights, for j = t and t + 128:
// the first or second 32 values (j & 1) of row j / 2 of w2, or of row j / 4
// of w1 (j & 2 clear) or of w3, which takes the tile's rows 64 to 127.
struct GgW { half4 v[16]; };
template <typename B>
inline GgW gg_load(device const B *w, device const B *w3, bool up, uint nb, uint n0, uint k0, uint t, Tab tab) {
  GgW o;
  for (uint s = 0; s < 2; s++) {
    uint j = t + 128 * s, c = k0 / 32 + (j & 1);
    float4 v[8];
    dq32((up && (j & 2) ? w3 : w) + (n0 + (up ? j / 4 : j / 2)) * nb + c / 8, c % 8, tab, v);
    for (uint i = 0; i < 8; i++) o.v[8 * s + i] = half4(v[i]);
  }
  return o;
}
inline void gg_store(threadgroup half *ws, GgW o, bool up, uint t) {
  for (uint s = 0; s < 2; s++) {
    uint j = t + 128 * s, row = up ? (j & 2) * 32 + j / 4 : j / 2;
    for (uint i = 0; i < 8; i++) *(threadgroup half4 *)(ws + row * 64 + 32 * (j & 1) + 4 * i) = o.v[8 * s + i];
  }
}
#define GG_MM(M, K)                                                                                                \
  threadgroup uint4 tab[Code<B>::tab];                                                                             \
  threadgroup half ws[128 * 64];                                                                                   \
  constexpr auto desc = matmul2d_descriptor(M, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
  matmul2d<desc, execution_simdgroups<4>> op;                                                                      \
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tx((device half *)xh, dextents<int32_t, 2>(K, npairs + 64)); \
  tensor<threadgroup half, extents<int32_t, 64, 128>, tensor_inline> tw(ws, extents<int32_t, 64, 128>());           \
  MoeTile tl = tiles[tg.x];                                                                                        \
  tables<B>(tab, t, 128);
#define GG_ACC(a) auto a = op.get_destination_cooperative_tensor<decltype(tx.slice(0, 0)), decltype(tw), float>();
#define GG_RUN(a, r)                       \
  if (r < tl.count) {                      \
    auto x = tx.slice(k0, tl.start + r);   \
    op.run(x, tw, a);                      \
  }

template <typename B>
kernel void gg_up_m(device const MoeTile *tiles [[buffer(0)]], device const half *xh [[buffer(1)]],
                    device const float *pw [[buffer(2)]], device half *hh [[buffer(3)]],
                    constant uint &npairs [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]]) {
  constexpr uint K = 5120;
  GG_MM(16, K)
  GG_ACC(a0) GG_ACC(a1) GG_ACC(a2) GG_ACC(a3)
  for (uint16_t i = 0; i < a0.get_capacity(); i++)
    if (a0.is_valid_element(i)) a0[i] = 0, a1[i] = 0, a2[i] = 0, a3[i] = 0;
  uint n0 = tg.y * 64;
  device const B *w1 = (device const B *)tl.p[0], *w3 = (device const B *)tl.p[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  GgW wr = gg_load(w1, w3, true, K / 256, n0, 0, t, tab);
  for (uint k0 = 0; k0 < K; k0 += 64) {
    gg_store(ws, wr, true, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    GG_RUN(a0, 0) GG_RUN(a1, 16) GG_RUN(a2, 32) GG_RUN(a3, 48)
    if (k0 + 64 < K) wr = gg_load(w1, w3, true, K / 256, n0, k0 + 64, t, tab);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // w1's and w3's column c of 16 pairs meet through threadgroup memory; each
  // simdgroup handles one 32-column block of one pair, fusing fp8_act -> half.
  threadgroup float *acc = (threadgroup float *)ws;
  tensor<threadgroup float, extents<int32_t, 128, 16>, tensor_inline> ta(acc, extents<int32_t, 128, 16>());
  for (uint s = 0; s < 4 && 16 * s < tl.count; s++) {
    if (s == 0) a0.store(ta);
    else if (s == 1) a1.store(ta);
    else if (s == 2) a2.store(ta);
    else a3.store(ta);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 16 * 64; i += 128) {
      uint r = 16 * s + i / 64, col = i % 64;
      float v = 0.0f;
      if (r < tl.count) {
        uint q = tl.start + r;
        float g = min(bf(acc[i / 64 * 128 + col]), 10.0f), u = clamp(bf(acc[i / 64 * 128 + 64 + col]), -10.0f, 10.0f);
        v = bf(g / (1.0f + exp(-g)) * u * pw[q]);
      }
      float qv = fp8_act(v);
      if (r < tl.count) hh[(ulong)(tl.start + r) * 2304u + n0 + col] = half(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <typename B>
kernel void gg_down_m(device const MoeTile *tiles [[buffer(0)]], device const half *xh [[buffer(1)]],
                      device float *y [[buffer(2)]], constant uint &npairs [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  constexpr uint K = 2304;
  GG_MM(32, K)
  GG_ACC(a0) GG_ACC(a1)
  for (uint16_t i = 0; i < a0.get_capacity(); i++)
    if (a0.is_valid_element(i)) a0[i] = 0, a1[i] = 0;
  uint n0 = tg.y * 128;
  device const B *w2 = (device const B *)tl.p[2];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  GgW wr = gg_load(w2, w2, false, K / 256, n0, 0, t, tab);
  for (uint k0 = 0; k0 < K; k0 += 64) {
    gg_store(ws, wr, false, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    GG_RUN(a0, 0) GG_RUN(a1, 32)
    if (k0 + 64 < K) wr = gg_load(w2, w2, false, K / 256, n0, k0 + 64, t, tab);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint16_t i = 0; i < a0.get_capacity(); i++)
    if (a0.is_valid_element(i)) {
      auto at = a0.get_multidimensional_index(i);
      for (uint s = 0; s < 2; s++) {
        uint r = 32 * s + at[1];
        if (r < tl.count) y[(tl.start + r) * 5120 + n0 + at[0]] = bf(s ? a1[i] : a0[i]);
      }
    }
}

// The pairs' rows of x (5120) as half, pair q's from token row ptok[q].
kernel void gg_gather(device const float4 *x [[buffer(0)]], device const int *ptok [[buffer(1)]],
                      device half4 *xh [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
  xh[i.y * 1280 + i.x] = half4(x[ptok[i.y] * 1280 + i.x]);
}
// Compile-time specialized accumulator streaming CNT (2..4) pair dot products
// through one sub-block decode without runtime count branches.
template <uint CNT>
struct DotN {
  float s0, s1, s2, s3;
  uint base;
  device const float4 *x0, *x1, *x2, *x3;
  inline void add(uint i, float4 v) {
    s0 += dot(v, x0[base + i]);
    if (CNT > 1u) s1 += dot(v, x1[base + i]);
    if (CNT > 2u) s2 += dot(v, x2[base + i]);
    if (CNT > 3u) s3 += dot(v, x3[base + i]);
  }
};

template <uint CNT>
inline void dq32_acc(device const block_iq2_xxs *b, uint ib, Tab tab, thread DotN<CNT> &a) {
  device const ushort *q = b->qs + 4 * ib;
  uint g = q[0] | uint(q[1]) << 16, s = q[2] | uint(q[3]) << 16;
  float db = float(b->d) * (0.5f + (s >> 28)) * 0.25f;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint4 w = tab[(g >> 8 * l) & 255] ^ tab[256 + ((s >> 7 * l) & 127)];
    a.add(2 * l, half4x(w.xy) * db);
    a.add(2 * l + 1, half4x(w.zw) * db);
  }
}
template <uint CNT>
inline void dq32_acc(device const block_iq2_xs *b, uint ib, Tab tab, thread DotN<CNT> &a) {
  uint sc = b->scales[ib];
  float d = float(b->d) * 0.25f, db0 = d * (0.5f + (sc & 15)), db1 = d * (0.5f + (sc >> 4));
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint q = b->qs[4 * ib + l];
    uint4 w = tab[q & 511] ^ tab[512 + (q >> 9)];
    float db = l < 2 ? db0 : db1;
    a.add(2 * l, half4x(w.xy) * db);
    a.add(2 * l + 1, half4x(w.zw) * db);
  }
}
template <uint CNT>
inline void dq32_acc(device const block_iq2_s *b, uint ib, Tab tab, thread DotN<CNT> &a) {
  device const ushort *q = (device const ushort *)(b->qs + 4 * ib), *p = (device const ushort *)(b->qs + 32 + 4 * ib);
  uint g = q[0] | uint(q[1]) << 16, sg = p[0] | uint(p[1]) << 16, sc = b->scales[ib], qh = b->qh[ib];
  float d = float(b->d) * 0.25f, db0 = d * (0.5f + (sc & 15)), db1 = d * (0.5f + (sc >> 4));
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint4 w = tab[((g >> 8 * l) & 255) | ((qh << (8 - 2 * l)) & 0x300)] ^ tab[1024 + ((sg >> 8 * l) & 255)];
    float db = l < 2 ? db0 : db1;
    a.add(2 * l, half4x(w.xy) * db);
    a.add(2 * l + 1, half4x(w.zw) * db);
  }
}
template <uint CNT>
inline void dq32_acc(device const block_iq3_xxs *b, uint ib, Tab tab, thread DotN<CNT> &a) {
  device const ushort *q = (device const ushort *)(b->qs + 8 * ib), *p = (device const ushort *)(b->qs + 64 + 4 * ib);
  uint g0 = q[0] | uint(q[1]) << 16, g1 = q[2] | uint(q[3]) << 16, s = p[0] | uint(p[1]) << 16;
  float db = float(b->d) * (0.5f + (s >> 28)) * 0.5f;
  threadgroup const uint2 *grid = (threadgroup const uint2 *)tab;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint k = (l < 2 ? g0 : g1) >> 16 * (l & 1);
    uint4 w = uint4(grid[k & 255], grid[(k >> 8) & 255]) ^ tab[128 + ((s >> 7 * l) & 127)];
    a.add(2 * l, half4x(w.xy) * db);
    a.add(2 * l + 1, half4x(w.zw) * db);
  }
}
template <uint CNT>
inline void dq32_acc(device const block_iq1_s *b, uint ib, Tab tab, thread DotN<CNT> &a) {
  device const ushort *q = (device const ushort *)(b->qs + 4 * ib);
  uint qs = q[0] | uint(q[1]) << 16, qh = b->qh[ib];
  float dl = float(b->d) * (2 * ((qh >> 12) & 7) + 1), dl24 = dl * 0x1p24f;
  float ml = dl * (qh & 0x8000 ? -1.125f : -0.875f);
  threadgroup const uint *grid = (threadgroup const uint *)tab;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint g = grid[((qs >> 8 * l) & 255) | (((qh >> 3 * l) & 7) << 8)];
    a.add(2 * l, sub4(g, 0, 0x000f000fu) * dl24 + ml);
    a.add(2 * l + 1, sub4(g, 4, 0x000f000fu) * dl24 + ml);
  }
}
template <uint CNT>
inline void dq32_acc(device const block_iq1_m *b, uint ib, Tab tab, thread DotN<CNT> &a) {
  ushort4 sc = *(device const ushort4 *)b->scales;
  uint qs = *(device const uint *)(b->qs + 4 * ib);
  uint qh = ((device const ushort *)b->qh)[ib];
  half d = as_type<half>(ushort((sc.x >> 12) | ((sc.y >> 8) & 0x00f0) | ((sc.z >> 4) & 0x0f00) | (sc.w & 0xf000)));
  uint sw = (ib < 2 ? sc.x : ib < 4 ? sc.y : ib < 6 ? sc.z : sc.w) >> 6 * (ib & 1);
  float df = float(d);
  float dl0 = df * (2 * (sw & 7) + 1), dl1 = df * (2 * ((sw >> 3) & 7) + 1);
  float dl0_24 = dl0 * 0x1p24f, dl1_24 = dl1 * 0x1p24f;
  threadgroup const uint *grid = (threadgroup const uint *)tab;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint h = qh >> 4 * l, g = grid[((qs >> 8 * l) & 255) | ((h & 7) << 8)];
    float dl = l < 2 ? dl0 : dl1;
    float dl24 = l < 2 ? dl0_24 : dl1_24;
    float ml = dl * (h & 8 ? -1.125f : -0.875f);
    a.add(2 * l, sub4(g, 0, 0x000f000fu) * dl24 + ml);
    a.add(2 * l + 1, sub4(g, 4, 0x000f000fu) * dl24 + ml);
  }
}
template <uint CNT>
inline void dq32_acc(device const block_q2_K *b, uint ib, Tab tab, thread DotN<CNT> &a) {
  (void)tab;
  uint n = ib / 4, j = ib % 4;
  float d = float(b->d), m = float(b->dmin);
  device const uint *qs = (device const uint *)(b->qs + 32 * n);
#pragma unroll
  for (uint h = 0; h < 2; h++) {
    uint sc = b->scales[8 * n + 2 * j + h];
    float dl24 = (d * (sc & 15)) * 0x1p24f, ml = m * (sc >> 4);
#pragma unroll
    for (uint i = 0; i < 4; i++)
      a.add(4 * h + i, sub4(qs[4 * h + i], 2 * j, 0x00030003u) * dl24 - ml);
  }
}

// Accumulate sub-block ib of an IQ3_S block into grouped input vectors.
template <uint CNT>
inline void dq32_acc(device const block_iq3_s *b, uint ib, Tab tab, thread DotN<CNT> &a) {
  device const uchar *qs = b->qs + 8 * ib;
  uint qh = b->qh[ib];
  uint sc = b->scales[ib / 2];
  float db = float(b->d) * (1.0f + 2.0f * float((sc >> (4 * (ib & 1))) & 15u));
  threadgroup const uint *grid = (threadgroup const uint *)tab;
  device const uchar *signs = b->signs + 4 * ib;
#pragma unroll
  for (uint l = 0; l < 4; l++) {
    uint i1 = uint(qs[2 * l]) | ((qh << (8 - 2 * l)) & 256u);
    uint i2 = uint(qs[2 * l + 1]) | ((qh << (7 - 2 * l)) & 256u);
    uint s = signs[l];
    a.add(2 * l, iq3s4(grid[i1], s) * db);
    a.add(2 * l + 1, iq3s4(grid[i2], s >> 4) * db);
  }
}
// Accumulate sub-block ib of a GGUF MXFP4 block into grouped input vectors.
template <uint CNT>
inline void dq32_acc(device const block_mxfp4 *b, uint ib, Tab tab, thread DotN<CNT> &a) {
  (void)tab;
  device const uchar *p = b->raw + 17 * ib;
  float scale = p[0] == 0 ? as_type<float>(0x00400000u) : e8m0(p[0]);
  uint u0 = mxfp4_word(p + 1), u1 = mxfp4_word(p + 5);
  uint u2 = mxfp4_word(p + 9), u3 = mxfp4_word(p + 13);
  a.add(0, mxfp4_low(u0, scale));
  a.add(1, mxfp4_low(u1, scale));
  a.add(2, mxfp4_low(u2, scale));
  a.add(3, mxfp4_low(u3, scale));
  a.add(4, mxfp4_high(u0, scale));
  a.add(5, mxfp4_high(u1, scale));
  a.add(6, mxfp4_high(u2, scale));
  a.add(7, mxfp4_high(u3, scale));
}

// Specialized helper computing CNT (2..4) grouped GGUF up projections without
// runtime count branches inside the dequantization loop.
template <typename B, uint CNT>
inline void gg_up_g_cnt(device const B *w1, device const B *w3, Tab tab, ExpertGroup eg,
                        device const float *x, device float *h, uint topk, uint tg_x,
                        uint sg, uint lane, threadgroup float (&block)[4][32]) {
  constexpr uint NB = 5120 / 256;
  device const float4 *x0 = (device const float4 *)(x + (ulong)eg.row[0] * 5120);
  device const float4 *x1 = (device const float4 *)(x + (ulong)eg.row[1] * 5120);
  device const float4 *x2 = CNT > 2u ? (device const float4 *)(x + (ulong)eg.row[2] * 5120) : x0;
  device const float4 *x3 = CNT > 3u ? (device const float4 *)(x + (ulong)eg.row[3] * 5120) : x0;
  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  float4 b0 = 0, b1 = 0, b2 = 0, b3 = 0;
  for (uint c = lane; c < NB * 8; c += 32) {
    uint base = 8u * c;
    for (uint r = 0; r < 4; r++) {
      DotN<CNT> d1 = {0, 0, 0, 0, base, x0, x1, x2, x3};
      dq32_acc(w1 + r * NB + c / 8, c % 8, tab, d1);
      a0[r] += d1.s0;
      a1[r] += d1.s1;
      if (CNT > 2u) a2[r] += d1.s2;
      if (CNT > 3u) a3[r] += d1.s3;
      DotN<CNT> d3 = {0, 0, 0, 0, base, x0, x1, x2, x3};
      dq32_acc(w3 + r * NB + c / 8, c % 8, tab, d3);
      b0[r] += d3.s0;
      b1[r] += d3.s1;
      if (CNT > 2u) b2[r] += d3.s2;
      if (CNT > 3u) b3[r] += d3.s3;
    }
  }
#define GG_UP_G_STORE(j, av, bv)                                                          \
  {                                                                                       \
    float4 ar = float4(simd_sum(av.x), simd_sum(av.y), simd_sum(av.z), simd_sum(av.w));   \
    float4 br = float4(simd_sum(bv.x), simd_sum(bv.y), simd_sum(bv.z), simd_sum(bv.w));   \
    if (lane < 4u) {                                                                      \
      float g = min(bf(ar[lane]), 10.0f), u = clamp(bf(br[lane]), -10.0f, 10.0f);         \
      block[j][sg * 4 + lane] = bf(g / (1.0f + exp(-g)) * u * eg.weight[j]);              \
    }                                                                                     \
  }
  GG_UP_G_STORE(0, a0, b0);
  GG_UP_G_STORE(1, a1, b1);
  if (CNT > 2u) GG_UP_G_STORE(2, a2, b2);
  if (CNT > 3u) GG_UP_G_STORE(3, a3, b3);
#undef GG_UP_G_STORE
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < CNT) {
    ulong pair = (ulong)eg.row[sg] * topk + eg.slot[sg];
    h[pair * 2304 + tg_x * 32 + lane] = fp8_act(block[sg][lane]);
  }
}

// These codes benefit from processing one routed row at a time. All rows
// share the staged codebook, with just one row's accumulators live per lane.
template <typename B> struct SerialRows { enum { enabled = 0 }; };
template <> struct SerialRows<block_iq1_s> { enum { enabled = 1 }; };
template <> struct SerialRows<block_iq2_xxs> { enum { enabled = 1 }; };
template <> struct SerialRows<block_iq2_xs> { enum { enabled = 1 }; };
template <> struct SerialRows<block_iq2_s> { enum { enabled = 1 }; };

// Expert-grouped GGUF up projection for m >= 2 small batches, bit-exact with gg_up.
// One threadgroup per ExpertGroup balances variable group sizes across GPU cores.
template <typename B>
kernel void gg_up_g(device const ExpertGroup *groups [[buffer(0)]], device const float *x [[buffer(1)]],
                    device float *h [[buffer(2)]], constant uint &topk [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 tab[Code<B>::tab];
  threadgroup float block[4][32];
  device const ExpertGroup &eg = groups[tg.y];
  uint cnt = eg.count;
  if (!cnt || !eg.p[0]) return;
  if (Code<B>::tab > 1) {
    tables<B>(tab, t, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint row = (tg.x * 8 + sg) * 4;
  constexpr uint NB = 5120 / 256;
  device const B *w1 = (device const B *)eg.p[0] + row * NB, *w3 = (device const B *)eg.p[1] + row * NB;
  if (!SerialRows<B>::enabled && cnt > 1u) {
    if (cnt == 2u) {
      gg_up_g_cnt<B, 2u>(w1, w3, tab, eg, x, h, topk, tg.x, sg, lane, block);
    } else if (cnt == 3u) {
      gg_up_g_cnt<B, 3u>(w1, w3, tab, eg, x, h, topk, tg.x, sg, lane, block);
    } else {
      gg_up_g_cnt<B, 4u>(w1, w3, tab, eg, x, h, topk, tg.x, sg, lane, block);
    }
    return;
  }
  for (uint j = 0; j < cnt; j++) {
    device const float4 *x0 = (device const float4 *)(x + (ulong)eg.row[j] * 5120);
    float4 a0 = 0, b0 = 0;
    for (uint c = lane; c < NB * 8; c += 32) {
      float4 xc[8];
      for (uint i = 0; i < 8; i++) xc[i] = x0[8u * c + i];
      for (uint r = 0; r < 4; r++) {
        a0[r] += dq32_dot(w1 + r * NB + c / 8, c % 8, tab, xc);
        b0[r] += dq32_dot(w3 + r * NB + c / 8, c % 8, tab, xc);
      }
    }
    a0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));
    b0 = float4(simd_sum(b0.x), simd_sum(b0.y), simd_sum(b0.z), simd_sum(b0.w));
    if (lane < 4u) {
      float g = min(bf(a0[lane]), 10.0f), u = clamp(bf(b0[lane]), -10.0f, 10.0f);
      block[j][sg * 4 + lane] = bf(g / (1.0f + exp(-g)) * u * eg.weight[j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < cnt) {
    ulong pair = (ulong)eg.row[sg] * topk + eg.slot[sg];
    h[pair * 2304 + tg.x * 32 + lane] = fp8_act(block[sg][lane]);
  }
}

// Specialized helper computing CNT (2..4) grouped GGUF down projections without
// runtime count branches inside the dequantization loop.
template <typename B, uint CNT>
inline void gg_down_g_cnt(device const B *w2, Tab tab, ExpertGroup eg, device const float *h,
                          device float *parts, uint topk, uint d, uint lane) {
  constexpr uint NB = 2304 / 256;
  device const float4 *h0 = (device const float4 *)(h + ((ulong)eg.row[0] * topk + eg.slot[0]) * 2304);
  device const float4 *h1 = (device const float4 *)(h + ((ulong)eg.row[1] * topk + eg.slot[1]) * 2304);
  device const float4 *h2 = CNT > 2u ? (device const float4 *)(h + ((ulong)eg.row[2] * topk + eg.slot[2]) * 2304) : h0;
  device const float4 *h3 = CNT > 3u ? (device const float4 *)(h + ((ulong)eg.row[3] * topk + eg.slot[3]) * 2304) : h0;
  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (uint c = lane; c < 64u; c += 32u) {
    uint base = 8u * c;
    for (uint r = 0; r < 4; r++) {
      DotN<CNT> acc = {0, 0, 0, 0, base, h0, h1, h2, h3};
      dq32_acc(w2 + r * NB + c / 8, c % 8, tab, acc);
      a0[r] += acc.s0;
      a1[r] += acc.s1;
      if (CNT > 2u) a2[r] += acc.s2;
      if (CNT > 3u) a3[r] += acc.s3;
    }
  }
  uint c_tail = 64u + (lane & 7u);
  DotN<CNT> tail = {0, 0, 0, 0, 8u * c_tail, h0, h1, h2, h3};
  dq32_acc(w2 + (lane >> 3) * NB + c_tail / 8, c_tail % 8, tab, tail);
#pragma unroll
  for (uint r = 0; r < 4; r++) {
    uint src_lane = 8u * r + (lane & 7u);
    float o0 = simd_shuffle(tail.s0, src_lane);
    float o1 = simd_shuffle(tail.s1, src_lane);
    float o2 = CNT > 2u ? simd_shuffle(tail.s2, src_lane) : 0;
    float o3 = CNT > 3u ? simd_shuffle(tail.s3, src_lane) : 0;
    if (lane < 8u) {
      a0[r] += o0;
      a1[r] += o1;
      if (CNT > 2u) a2[r] += o2;
      if (CNT > 3u) a3[r] += o3;
    }
  }
#define GG_DOWN_G_STORE(j, av)                                                                          \
  {                                                                                                     \
    float4 ar = float4(bf(simd_sum(av.x)), bf(simd_sum(av.y)), bf(simd_sum(av.z)), bf(simd_sum(av.w))); \
    if (lane == 0u) {                                                                                   \
      ulong base_p = ((ulong)eg.row[j] * 5120 + d) * 8 + eg.slot[j];                                    \
      for (uint r = 0; r < 4; r++) parts[base_p + r * 8] = ar[r];                                       \
    }                                                                                                   \
  }
  GG_DOWN_G_STORE(0, a0);
  GG_DOWN_G_STORE(1, a1);
  if (CNT > 2u) GG_DOWN_G_STORE(2, a2);
  if (CNT > 3u) GG_DOWN_G_STORE(3, a3);
#undef GG_DOWN_G_STORE
}

// Expert-grouped GGUF down projection writing per-(row, slot) parts for moe_parts_m.
// One threadgroup per ExpertGroup balances variable group sizes across GPU cores.
template <typename B>
kernel void gg_down_g(device const ExpertGroup *groups [[buffer(0)]], device const float *h [[buffer(1)]],
                      device float *parts [[buffer(2)]], constant uint &topk [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 tab[Code<B>::tab];
  device const ExpertGroup &eg = groups[tg.y];
  uint cnt = eg.count;
  if (!cnt || !eg.p[0]) return;
  if (Code<B>::tab > 1) {
    tables<B>(tab, t, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint d = (tg.x * 8 + sg) * 4;
  constexpr uint NB = 2304 / 256;
  device const B *w2 = (device const B *)eg.p[2] + d * NB;
  if (!SerialRows<B>::enabled && cnt > 1u) {
    if (cnt == 2u) {
      gg_down_g_cnt<B, 2u>(w2, tab, eg, h, parts, topk, d, lane);
    } else if (cnt == 3u) {
      gg_down_g_cnt<B, 3u>(w2, tab, eg, h, parts, topk, d, lane);
    } else {
      gg_down_g_cnt<B, 4u>(w2, tab, eg, h, parts, topk, d, lane);
    }
    return;
  }
  for (uint j = 0; j < cnt; j++) {
    device const float4 *h0 = (device const float4 *)(h + ((ulong)eg.row[j] * topk + eg.slot[j]) * 2304);
    float4 a0 = 0, hc[8];
    for (uint c = lane; c < 64u; c += 32u) {
      for (uint i = 0; i < 8; i++) hc[i] = h0[8u * c + i];
      for (uint r = 0; r < 4; r++)
        a0[r] += dq32_dot(w2 + r * NB + c / 8, c % 8, tab, hc);
    }
    uint c_tail = 64u + (lane & 7u);
    for (uint i = 0; i < 8; i++) hc[i] = h0[8u * c_tail + i];
    float ts = dq32_dot(w2 + (lane >> 3) * NB + c_tail / 8, c_tail % 8, tab, hc);
#pragma unroll
    for (uint r = 0; r < 4; r++) {
      float o0 = simd_shuffle(ts, 8u * r + (lane & 7u));
      if (lane < 8u) a0[r] += o0;
    }
    float4 ar = float4(bf(simd_sum(a0.x)), bf(simd_sum(a0.y)), bf(simd_sum(a0.z)), bf(simd_sum(a0.w)));
    if (lane == 0u) {
      ulong base_p = ((ulong)eg.row[j] * 5120 + d) * 8 + eg.slot[j];
      for (uint r = 0; r < 4; r++) parts[base_p + r * 8] = ar[r];
    }
  }
}

typedef decltype(gg_up<block_q2_K>) gg_up_t;
typedef decltype(gg_down<block_q2_K>) gg_down_t;
typedef decltype(gg_up_g<block_q2_K>) gg_up_g_t;
typedef decltype(gg_down_g<block_q2_K>) gg_down_g_t;
typedef decltype(gg_up_m<block_q2_K>) gg_up_m_t;
typedef decltype(gg_down_m<block_q2_K>) gg_down_m_t;
// Original Q6_K blocks used by GGUF decoding and the load-time conversion.
struct block_q6_K { uchar ql[128]; uchar qh[64]; char scales[16]; half d; };
inline void dq32(device const block_q6_K *b, uint ib, Tab tab, thread float4 *v) {
  (void)tab;
  uint n = ib / 4, j = ib % 4, shl = 4 * (j / 2), shh = 2 * j;
  device const uchar *ql = b->ql + 64 * n + 32 * (j & 1), *qh = b->qh + 32 * n;
  float d = float(b->d);
  float s0 = d * float(b->scales[8 * n + 2 * j]);
  float s1 = d * float(b->scales[8 * n + 2 * j + 1]);
#pragma unroll
  for (uint i = 0; i < 8; i++) {
    uint lo = as_type<uint>(uchar4(*(device const packed_uchar4 *)(ql + 4 * i)));
    uint hi = as_type<uint>(uchar4(*(device const packed_uchar4 *)(qh + 4 * i)));
    uint q = ((lo >> shl) & 0x0f0f0f0fu) | (((hi >> shh) & 0x03030303u) << 4);
    // Each code is 0..63. Add 96 without byte carries, then flip the sign bit
    // to subtract 32 in all four bytes before converting to floats.
    float4 centered = float4(as_type<char4>((q + 0x60606060u) ^ 0x80808080u));
    v[i] = centered * (i < 4 ? s0 : s1);
  }
}
// The Q6_K vocabulary head is shared by the target and the draft. Each
// 5120-column row spans five tiles. One SIMD group handles four Q6_K blocks
// per tile, with 32 successive values per lane.
constant uint Q6_TILE_BYTES = 4 * sizeof(block_q6_K);
constant uint Q6_SCALES = 6 * 32 * sizeof(uint);    // After the six code planes.
constant uint Q6_FACTORS = Q6_SCALES + 32 * sizeof(char2);  // After the signed scale pairs.
constant uint Q6_BYTE_LO = 0x03030303u;  // Two spare bits per byte.
constant uint Q6_BYTE_HI = ~Q6_BYTE_LO;  // Six signed code bits per byte.

// Change only the in-memory order, once per load. Each lane packs its 32
// codes into six words. Three words hold sixteen values, the first twelve
// as signed six-bit bytes shifted left by two. Their unused bit pairs hold
// the final four codes. The original scales and factors are copied verbatim.
kernel void gg_pack_head(device uchar *weights [[buffer(0)]], uint t [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  device uchar *tile = weights + (t / 32) * Q6_TILE_BYTES;
  device const block_q6_K *block = (device const block_q6_K *)tile + lane / 8;
  uint sub = lane % 8, j = sub % 4;
  device const uchar *lo = block->ql + 64 * (sub / 4) + 32 * (j % 2);
  device const uchar *hi = block->qh + 32 * (sub / 4);
  ushort scales = ((device const ushort *)block->scales)[sub];
  ushort factor = as_type<ushort>(block->d);
  uint codes[8];
#pragma unroll
  for (uint i = 0; i < 8; i++) {
    uint l = as_type<uint>(uchar4(*(device const packed_uchar4 *)(lo + 4 * i)));
    uint h = as_type<uint>(uchar4(*(device const packed_uchar4 *)(hi + 4 * i)));
    uint q = ((l >> (4 * (j / 2))) & 0x0f0f0f0fu) | (((h >> (2 * j)) & Q6_BYTE_LO) << 4);
    codes[i] = q ^ 0x20202020u;
  }
  // Stores overlap other lanes' source bytes. Every tile is independent.
  simdgroup_barrier(mem_flags::mem_device);
  for (uint g = 0; g < 2; g++) {
    for (uint i = 0; i < 3; i++) {
      uint tail = (codes[4 * g + 3] >> (2 * i)) & Q6_BYTE_LO;
      ((device uint *)tile)[32 * (3 * g + i) + lane] = (codes[4 * g + i] << 2) | tail;
    }
  }
  ((device ushort *)(tile + Q6_SCALES))[lane] = scales;
  if (sub == 0) ((device ushort *)(tile + Q6_FACTORS))[lane / 8] = factor;
}

// M is the number of input tokens and R the number of vocabulary rows per
// SIMD group. Keep the same eight dot products per 32-element partial sum
// and the same order of five partial sums as in single-token decode.
template <uint M, uint R>
kernel void gg_head(device const uchar *weights [[buffer(0)]], device const float *x [[buffer(1)]],
                    device float *y [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint dim = 5120, vocab = 129280;
  // One tile holds four blocks of 256 weights. Input vectors use float4.
  constexpr uint tiles = dim / 1024, stride = dim / 4;
  uint row = (tg * 8 + sg) * R;
  float acc[M][R] = {};
  for (uint c = 0; c < tiles; c++) {
    for (uint r = 0; r < R; r++) {
      device const uchar *tile = weights + ((row + r) * tiles + c) * Q6_TILE_BYTES;
      float sums[M] = {};
      float d = float(((device const half *)(tile + Q6_FACTORS))[lane / 8]);
      char2 s = ((device const char2 *)(tile + Q6_SCALES))[lane];
      float scale[2] = {d * float(s.x) * 0.25f, d * float(s.y) * 0.25f};
#pragma unroll
      for (uint g = 0; g < 2; g++) {
        device const uint *u = (device const uint *)tile + lane + g * 96;
        uint q[4] = {u[0], u[32], u[64], 0};
        q[3] = ((q[0] & Q6_BYTE_LO) << 2) | ((q[1] & Q6_BYTE_LO) << 4) | ((q[2] & Q6_BYTE_LO) << 6);
#pragma unroll
        for (uint i = 0; i < 4; i++) {
          float4 v = float4(as_type<char4>(q[i] & Q6_BYTE_HI)) * scale[g];
#pragma unroll
          for (uint j = 0; j < M; j++)
            sums[j] += dot(v, ((device const float4 *)x)[stride * j + 256 * c + 8 * lane + g * 4 + i]);
        }
      }
#pragma unroll
      for (uint j = 0; j < M; j++) acc[j][r] += sums[j];
    }
  }
#pragma unroll
  for (uint j = 0; j < M; j++) {
#pragma unroll
    for (uint r = 0; r < R; r++) {
      float t = simd_sum(acc[j][r]);
      if (lane == 0) y[j * vocab + row + r] = t;
    }
  }
}
typedef decltype(gg_head<1, 1>) gg_head_t;
// Middle widths fit two vocabulary rows per SIMD group.
#define GG_HEAD(m, rows) template [[host_name("gg_head" #m)]] kernel gg_head_t gg_head<m, rows>;
GG_HEAD(1, 1)
GG_HEAD(2, 1)
GG_HEAD(3, 2)
GG_HEAD(4, 2)
GG_HEAD(5, 2)
GG_HEAD(6, 2)
GG_HEAD(7, 1)
GG_HEAD(8, 1)
#undef GG_HEAD

#define GG_KERNELS(B, name)                                                                \
  template [[host_name("gg_up_" name)]] kernel gg_up_t gg_up<B>;                           \
  template [[host_name("gg_down_" name)]] kernel gg_down_t gg_down<B>;                     \
  template [[host_name("gg_up_g_" name)]] kernel gg_up_g_t gg_up_g<B>;                     \
  template [[host_name("gg_down_g_" name)]] kernel gg_down_g_t gg_down_g<B>;               \
  template [[host_name("gg_up_m_" name)]] kernel gg_up_m_t gg_up_m<Tiled<B>::type>;         \
  template [[host_name("gg_down_m_" name)]] kernel gg_down_m_t gg_down_m<Tiled<B>::type>;
GG_KERNELS(block_q2_K, "q2_k")
GG_KERNELS(block_iq2_xxs, "iq2_xxs")
GG_KERNELS(block_iq2_xs, "iq2_xs")
GG_KERNELS(block_iq2_s, "iq2_s")
GG_KERNELS(block_iq3_xxs, "iq3_xxs")
GG_KERNELS(block_iq3_s, "iq3_s")
GG_KERNELS(block_iq1_s, "iq1_s")
GG_KERNELS(block_iq1_m, "iq1_m")
GG_KERNELS(block_mxfp4, "mxfp4")
