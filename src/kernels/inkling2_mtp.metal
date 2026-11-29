// Inkling-2-Mini MTP (DSpark/DFlare + Markov RNN) Metal kernels.
//
// Shapes match config.json mtp_config:
//   3 draft layers (local SWA 1024 on layers 0, 2; global on layer 1),
//   hidden = 2304, heads = 24, kv_heads = 8, head_dim = 128, inter = 9216,
//   block_size = 8 (1 anchor + 7 mask slots), markov_rank = 256,
//   rope_theta = 1e6 (NeoX split-half), 4 target layer taps [5, 23, 41, 48].

// Model geometry constants for Inkling-2-Mini MTP.
constant uint INK2_MTP_DIM = 2304u;
constant uint INK2_MTP_HEADS = 24u;
constant uint INK2_MTP_KV_HEADS = 8u;
constant uint INK2_MTP_GQA = INK2_MTP_HEADS / INK2_MTP_KV_HEADS;
constant uint INK2_MTP_HEAD_DIM = 128u;
constant uint INK2_MTP_HALF_HEAD = INK2_MTP_HEAD_DIM / 2u;
constant uint INK2_MTP_KV_DIM = INK2_MTP_KV_HEADS * INK2_MTP_HEAD_DIM;
constant uint INK2_MTP_Q_DIM = INK2_MTP_HEADS * INK2_MTP_HEAD_DIM;
constant uint INK2_MTP_MARKOV_RANK = 256u;
constant uint INK2_MTP_RNN_IN = 2u * INK2_MTP_MARKOV_RANK + 2u * INK2_MTP_DIM;
constant uint INK2_MTP_RNN_OUT = 3u * INK2_MTP_MARKOV_RANK;
constant uint INK2_MTP_VEC4_LANES = 4u;
constant uint INK2_MTP_SIMD_WIDTH = 32u;
constant uint INK2_MTP_ROW_THREADS = 256u;
constant uint INK2_MTP_ROW_SGS = INK2_MTP_ROW_THREADS / INK2_MTP_SIMD_WIDTH;
constant uint INK2_MTP_HEAD_SGS = INK2_MTP_HALF_HEAD / INK2_MTP_SIMD_WIDTH;
constant uint INK2_MTP_ATTEND_SGS = 4u;
constant uint INK2_MTP_ATTEND_BLOCK_ROWS = 4u;
constant uint INK2_MTP_ATTEND_ROW_HALVES = 2u;
constant uint INK2_MTP_PART_FLOATS = INK2_MTP_HEAD_DIM + 2u;
constant uint INK2_MTP_BF16_SHIFT = 16u;
constant float INK2_MTP_ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
constant uint INK2_MTP_FUSE_MAX_ELEMS = 12u; // Covers dim up to 3072.
constant uint INK2_MTP_MAX_STEPS = 7u;
constant uint INK2_MTP_BUILD_M = 16u;
constant uint INK2_MTP_BUILD_N = 128u;
constant uint INK2_MTP_BUILD_K = 64u;
constant uint INK2_MTP_BUILD_SGS = 4u;
constant float INK2_MTP_CAUCHY_MARGIN = 1.002f;
constant float INK2_MTP_CAUCHY_SLACK = 1e-4f;
constant float INK2_MTP_SOFTCAP_SAFE_MAX = 260.0f;

// Converts raw BF16 bit pattern to FP32.
static inline float ink2_mtp_bf16_to_f32(ushort bits) {
  return as_type<float>(uint(bits) << INK2_MTP_BF16_SHIFT);
}

// Per-row target address for batched f_rnn ring writes.
struct Ink2MtpFrnnTarget {
  ulong ring;
  uint pos;
  uint pad;
};

// Per-row target addresses for batched MTP context KV writes.
struct Ink2MtpKvTarget {
  ulong k;
  ulong v;
  uint pos;
  uint ring_rows;
};

// Parameters for ink2_mtp_fuse_norm.
struct Ink2MtpFuseParam {
  float w0;
  float w1;
  float w2;
  float w3;
  uint rows;
  uint tap_stride;
  uint dim;
  uint pos0;
  uint frnn_ring;
  uint batched;
  float eps;
};

// Parameters for ink2_mtp_ctx_kv_store.
struct Ink2MtpCtxKvParam {
  uint rows;
  uint pos0;
  uint ring_rows;
  uint batched;
  float rope_theta;
  float eps;
  uint page_shift;
  uint k_slice_off;
  uint v_slice_off;
};

// Parameters for ink2_mtp_block_init.
struct Ink2MtpBlockInitParam {
  uint anchor;
  uint dim;
  float eps;
};

// Parameters for ink2_mtp_block_qk_prep.
struct Ink2MtpBlockQkParam {
  uint pos0;
  float rope_theta;
  float eps;
};

// Parameters for ink2_mtp_attend_part and ink2_mtp_attend_combine.
struct Ink2MtpAttendParam {
  uint pos0;
  uint block;
  uint ring_rows;
  uint window;
  uint nparts;
  uint part_stride;
  uint page_shift;
  uint k_slice_off;
  uint v_slice_off;
};

// Parameters for ink2_mtp_markov_concat, gru, and add.
struct Ink2MtpMarkovParam {
  uint step_idx;
  uint pos0;
  uint frnn_ring;
  uint dim;
  uint rank;
};

// Mixes 4 target taps with softmax weights p.w0..p.w3 and applies weighted
// RMSNorm. Writes contiguous rows when frnn_ring == 0, or into the rolling
// f_rnn ring when frnn_ring > 0.
// Grid: (rows, 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_fuse_norm(
    device const float *taps [[buffer(0)]],
    device const float *norm_w [[buffer(1)]],
    device float *out [[buffer(2)]],
    device const Ink2MtpFrnnTarget *tgt [[buffer(3)]],
    constant Ink2MtpFuseParam &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint r = tg;
  if (r >= p.rows) return;
  uint dim = p.dim;
  ulong tap_floats = ulong(p.tap_stride) * ulong(dim);
  device const float *t0 = taps + ulong(r) * dim;
  device const float *t1 = t0 + tap_floats;
  device const float *t2 = t1 + tap_floats;
  device const float *t3 = t2 + tap_floats;

  float vals[INK2_MTP_FUSE_MAX_ELEMS];
  float s2 = 0.0f;
  uint k = 0;
  for (uint d = tid; d < dim; d += INK2_MTP_ROW_THREADS, k++) {
    float v = p.w0 * t0[d] + p.w1 * t1[d] + p.w2 * t2[d] + p.w3 * t3[d];
    vals[k] = v;
    s2 += v * v;
  }
  s2 = simd_sum(s2);
  threadgroup float sm[INK2_MTP_ROW_SGS];
  if (lane == 0) sm[sg] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float tot = lane < INK2_MTP_ROW_SGS ? sm[lane] : 0.0f;
    tot = simd_sum(tot);
    if (lane == 0) sm[0] = rsqrt(tot / float(dim) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = sm[0];

  device float *dst;
  if (p.frnn_ring == 0u) {
    dst = out + ulong(r) * dim;
  } else if (p.batched) {
    Ink2MtpFrnnTarget tr = tgt[r];
    uint slot = tr.pos % p.frnn_ring;
    dst = (device float *)tr.ring + ulong(slot) * dim;
  } else {
    uint slot = (p.pos0 + r) % p.frnn_ring;
    dst = out + ulong(slot) * dim;
  }

  k = 0;
  for (uint d = tid; d < dim; d += INK2_MTP_ROW_THREADS, k++) {
    dst[d] = vals[k] * inv * norm_w[d];
  }
}

// Applies per-head RMSNorm and NeoX split-half RoPE to context K rows and
// stores BF16 K and V rows into one draft layer's context KV cache.
// Grid: (8, rows, 1), TG: (64, 1, 1).
kernel void ink2_mtp_ctx_kv_store(
    device const float *k_raw [[buffer(0)]],
    device const float *v_raw [[buffer(1)]],
    device const float *k_norm [[buffer(2)]],
    device bfloat *k_dst [[buffer(3)]],
    device bfloat *v_dst [[buffer(4)]],
    device const Ink2MtpKvTarget *tgt [[buffer(5)]],
    constant Ink2MtpCtxKvParam &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint kh = tg.x;
  uint r = tg.y;
  if (kh >= INK2_MTP_KV_HEADS || r >= p.rows) return;
  uint d0 = tid;
  uint d1 = tid + INK2_MTP_HALF_HEAD;
  ulong in_off = ulong(r) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM;
  float k0 = k_raw[in_off + d0];
  float k1 = k_raw[in_off + d1];
  float v0 = v_raw[in_off + d0];
  float v1 = v_raw[in_off + d1];

  float s2 = simd_sum(k0 * k0 + k1 * k1);
  threadgroup float sm[INK2_MTP_HEAD_SGS];
  if (lane == 0) sm[sg] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sm[0] + sm[1]) / float(INK2_MTP_HEAD_DIM) + p.eps);

  float x0 = k0 * inv * k_norm[d0];
  float x1 = k1 * inv * k_norm[d1];

  uint pos;
  device bfloat *kd;
  device bfloat *vd;
  if (p.page_shift) {
    pos = p.batched ? tgt[r].pos : (p.pos0 + r);
    device const ulong *addrs =
        p.batched ? (device const ulong *)tgt[r].k : (device const ulong *)k_dst;
    ulong page_base = addrs[pos >> p.page_shift];
    uint slot = pos & ((1u << p.page_shift) - 1u);
    ulong kv_off = ulong(slot) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM;
    kd = (device bfloat *)(page_base + p.k_slice_off) + kv_off;
    vd = (device bfloat *)(page_base + p.v_slice_off) + kv_off;
  } else if (p.batched) {
    Ink2MtpKvTarget tr = tgt[r];
    pos = tr.pos;
    uint slot = tr.ring_rows ? (pos % tr.ring_rows) : pos;
    ulong kv_off = ulong(slot) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM;
    kd = (device bfloat *)tr.k + kv_off;
    vd = (device bfloat *)tr.v + kv_off;
  } else {
    pos = p.pos0 + r;
    uint slot = p.ring_rows ? (pos % p.ring_rows) : pos;
    ulong kv_off = ulong(slot) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM;
    kd = k_dst + kv_off;
    vd = v_dst + kv_off;
  }

  float freq = pow(p.rope_theta, -float(2u * d0) / float(INK2_MTP_HEAD_DIM));
  float ang = float(pos) * freq;
  float cs = cos(ang);
  float sn = sin(ang);
  kd[d0] = bfloat(x0 * cs - x1 * sn);
  kd[d1] = bfloat(x0 * sn + x1 * cs);
  vd[d0] = bfloat(v0);
  vd[d1] = bfloat(v1);
}

// Applies per-head RMSNorm and NeoX split-half RoPE to context K rows and
// stores packed FP8 E4M3 K and V rows with per-head FP16 scales.
// Grid: (8, rows, 1), TG: (64, 1, 1).
kernel void ink2_mtp_ctx_kv_store_fp8(
    device const float *k_raw [[buffer(0)]],
    device const float *v_raw [[buffer(1)]],
    device const float *k_norm [[buffer(2)]],
    device uchar *k_dst [[buffer(3)]],
    device uchar *v_dst [[buffer(4)]],
    device const Ink2MtpKvTarget *tgt [[buffer(5)]],
    constant Ink2MtpCtxKvParam &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint kh = tg.x;
  uint r = tg.y;
  if (kh >= INK2_MTP_KV_HEADS || r >= p.rows) return;
  uint d0 = tid;
  uint d1 = tid + INK2_MTP_HALF_HEAD;
  ulong in_off = ulong(r) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM;
  float k0 = k_raw[in_off + d0];
  float k1 = k_raw[in_off + d1];
  float v0 = v_raw[in_off + d0];
  float v1 = v_raw[in_off + d1];

  float s2 = simd_sum(k0 * k0 + k1 * k1);
  threadgroup float sm[INK2_MTP_HEAD_SGS];
  threadgroup float sm_k[INK2_MTP_HEAD_SGS];
  threadgroup float sm_v[INK2_MTP_HEAD_SGS];
  if (lane == 0) sm[sg] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sm[0] + sm[1]) / float(INK2_MTP_HEAD_DIM) + p.eps);

  float x0 = k0 * inv * k_norm[d0];
  float x1 = k1 * inv * k_norm[d1];

  uint pos;
  device uchar *krow;
  device uchar *vrow;
  if (p.page_shift) {
    pos = p.batched ? tgt[r].pos : (p.pos0 + r);
    device const ulong *addrs =
        p.batched ? (device const ulong *)tgt[r].k : (device const ulong *)k_dst;
    ulong page_base = addrs[pos >> p.page_shift];
    uint slot = pos & ((1u << p.page_shift) - 1u);
    ulong row_off = ulong(slot) * INK2_FP8_KV_ROW_BYTES;
    krow = (device uchar *)(page_base + p.k_slice_off) + row_off;
    vrow = (device uchar *)(page_base + p.v_slice_off) + row_off;
  } else if (p.batched) {
    Ink2MtpKvTarget tr = tgt[r];
    pos = tr.pos;
    uint slot = tr.ring_rows ? (pos % tr.ring_rows) : pos;
    ulong row_off = ulong(slot) * INK2_FP8_KV_ROW_BYTES;
    krow = (device uchar *)tr.k + row_off;
    vrow = (device uchar *)tr.v + row_off;
  } else {
    pos = p.pos0 + r;
    uint slot = p.ring_rows ? (pos % p.ring_rows) : pos;
    ulong row_off = ulong(slot) * INK2_FP8_KV_ROW_BYTES;
    krow = k_dst + row_off;
    vrow = v_dst + row_off;
  }

  float freq = pow(p.rope_theta, -float(2u * d0) / float(INK2_MTP_HEAD_DIM));
  float ang = float(pos) * freq;
  float cs = cos(ang);
  float sn = sin(ang);
  float rk0 = x0 * cs - x1 * sn;
  float rk1 = x0 * sn + x1 * cs;

  float kmax = simd_max(max(fabs(rk0), fabs(rk1)));
  float vmax = simd_max(max(fabs(v0), fabs(v1)));
  if (lane == 0) {
    sm_k[sg] = kmax;
    sm_v[sg] = vmax;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float k_amax = max(sm_k[0], sm_k[1]);
  float v_amax = max(sm_v[0], sm_v[1]);

  half ks256 = ink2_fp8_head_scale256(k_amax);
  half vs256 = ink2_fp8_head_scale256(v_amax);
  float k_inv = k_amax > 0.0f ? (INK2_FP8_SCALE / float(ks256)) : 0.0f;
  float v_inv = v_amax > 0.0f ? (INK2_FP8_SCALE / float(vs256)) : 0.0f;

  device uchar *kd = krow + ulong(kh) * INK2_MTP_HEAD_DIM;
  device uchar *vd = vrow + ulong(kh) * INK2_MTP_HEAD_DIM;
  kd[d0] = k_amax > 0.0f ? ink2_fp8_encode(rk0 * k_inv) : 0u;
  kd[d1] = k_amax > 0.0f ? ink2_fp8_encode(rk1 * k_inv) : 0u;
  vd[d0] = v_amax > 0.0f ? ink2_fp8_encode(v0 * v_inv) : 0u;
  vd[d1] = v_amax > 0.0f ? ink2_fp8_encode(v1 * v_inv) : 0u;
  if (tid == 0u) {
    ((device half *)(krow + INK2_FP8_KV_SCALES_OFF))[kh] = ks256;
    ((device half *)(vrow + INK2_FP8_KV_SCALES_OFF))[kh] = vs256;
  }
}

// Initializes the 8-row draft block input: row 0 is RMSNorm(embed[anchor],
// embed_norm) and rows 1..7 are mask_embed.
// Grid: (block_size, 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_block_init(
    device const ushort *embed_w [[buffer(0)]],
    device const float *embed_norm [[buffer(1)]],
    device const float *mask_embed [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Ink2MtpBlockInitParam &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint r = tg;
  uint dim = p.dim;
  device float *dst = out + ulong(r) * dim;
  if (r > 0u) {
    for (uint d = tid; d < dim; d += INK2_MTP_ROW_THREADS) {
      dst[d] = mask_embed[d];
    }
    return;
  }
  device const ushort *src = embed_w + ulong(p.anchor) * dim;
  float vals[INK2_MTP_FUSE_MAX_ELEMS];
  float s2 = 0.0f;
  uint k = 0;
  for (uint d = tid; d < dim; d += INK2_MTP_ROW_THREADS, k++) {
    float v = ink2_mtp_bf16_to_f32(src[d]);
    vals[k] = v;
    s2 += v * v;
  }
  s2 = simd_sum(s2);
  threadgroup float sm[INK2_MTP_ROW_SGS];
  if (lane == 0) sm[sg] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float tot = lane < INK2_MTP_ROW_SGS ? sm[lane] : 0.0f;
    tot = simd_sum(tot);
    if (lane == 0) sm[0] = rsqrt(tot / float(dim) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = sm[0];
  k = 0;
  for (uint d = tid; d < dim; d += INK2_MTP_ROW_THREADS, k++) {
    dst[d] = vals[k] * inv * embed_norm[d];
  }
}

// Applies per-head RMSNorm and NeoX split-half RoPE to draft-block Q and K and
// casts Q, K, V to BF16 for attention.
// Grid: (24 + 8, block_size, 1), TG: (64, 1, 1).
kernel void ink2_mtp_block_qk_prep(
    device const float *q_raw [[buffer(0)]],
    device const float *k_raw [[buffer(1)]],
    device const float *v_raw [[buffer(2)]],
    device const float *q_norm [[buffer(3)]],
    device const float *k_norm [[buffer(4)]],
    device bfloat *q_blk [[buffer(5)]],
    device bfloat *k_blk [[buffer(6)]],
    device bfloat *v_blk [[buffer(7)]],
    constant Ink2MtpBlockQkParam &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint hx = tg.x;
  uint r = tg.y;
  uint d0 = tid;
  uint d1 = tid + INK2_MTP_HALF_HEAD;
  uint pos = p.pos0 + r;
  float freq = pow(p.rope_theta, -float(2u * d0) / float(INK2_MTP_HEAD_DIM));
  float ang = float(pos) * freq;
  float cs = cos(ang);
  float sn = sin(ang);

  threadgroup float sm[INK2_MTP_HEAD_SGS];
  if (hx < INK2_MTP_HEADS) {
    ulong off = ulong(r) * INK2_MTP_Q_DIM + ulong(hx) * INK2_MTP_HEAD_DIM;
    float q0 = q_raw[off + d0];
    float q1 = q_raw[off + d1];
    float s2 = simd_sum(q0 * q0 + q1 * q1);
    if (lane == 0) sm[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sm[0] + sm[1]) / float(INK2_MTP_HEAD_DIM) + p.eps);
    float x0 = q0 * inv * q_norm[d0];
    float x1 = q1 * inv * q_norm[d1];
    q_blk[off + d0] = bfloat(x0 * cs - x1 * sn);
    q_blk[off + d1] = bfloat(x0 * sn + x1 * cs);
    return;
  }

  uint kh = hx - INK2_MTP_HEADS;
  ulong off = ulong(r) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM;
  float k0 = k_raw[off + d0];
  float k1 = k_raw[off + d1];
  float v0 = v_raw[off + d0];
  float v1 = v_raw[off + d1];
  float s2 = simd_sum(k0 * k0 + k1 * k1);
  if (lane == 0) sm[sg] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sm[0] + sm[1]) / float(INK2_MTP_HEAD_DIM) + p.eps);
  float x0 = k0 * inv * k_norm[d0];
  float x1 = k1 * inv * k_norm[d1];
  k_blk[off + d0] = bfloat(x0 * cs - x1 * sn);
  k_blk[off + d1] = bfloat(x0 * sn + x1 * cs);
  v_blk[off + d0] = bfloat(v0);
  v_blk[off + d1] = bfloat(v1);
}

// Noncausal FlashDecoding attention partition over committed context KV
// [ctx_lo, pos0) followed by all draft block rows [0, block). Processes all 3
// GQA query heads sharing one KV head in a single pass.
// Grid: (8, nparts, block), TG: (128, 1, 1).
kernel void ink2_mtp_attend_part(
    device const bfloat *q_blk [[buffer(0)]],
    device const bfloat *k_ctx [[buffer(1)]],
    device const bfloat *v_ctx [[buffer(2)]],
    device const bfloat *k_blk [[buffer(3)]],
    device const bfloat *v_blk [[buffer(4)]],
    device float *part_out [[buffer(5)]],
    constant Ink2MtpAttendParam &p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint kh = tg.x;
  uint part = tg.y;
  uint r = tg.z;
  uint ctx_lo = (p.window > 0u && p.pos0 > p.window) ? (p.pos0 - p.window) : 0u;
  uint ctx_len = p.pos0 - ctx_lo;
  uint total_k = ctx_len + p.block;
  uint per = (total_k + p.nparts - 1u) / p.nparts;
  uint k_beg = part * per;
  uint k_end = min(total_k, k_beg + per);

  uint d_base = lane * INK2_MTP_VEC4_LANES;
  float4 qv[INK2_MTP_GQA];
  float m[INK2_MTP_GQA];
  float l[INK2_MTP_GQA];
  float4 ov[INK2_MTP_GQA];
  for (uint g = 0u; g < INK2_MTP_GQA; g++) {
    uint h = kh * INK2_MTP_GQA + g;
    device const bfloat *qr =
        q_blk + ulong(r) * INK2_MTP_Q_DIM + ulong(h) * INK2_MTP_HEAD_DIM + d_base;
    qv[g] = float4(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])) *
            INK2_MTP_ATTN_SCALE;
    m[g] = -INFINITY;
    l[g] = 0.0f;
    ov[g] = float4(0.0f);
  }

  device const ulong *page_addrs = p.page_shift ? (device const ulong *)k_ctx : nullptr;
  uint page_mask = p.page_shift ? ((1u << p.page_shift) - 1u) : 0u;
  uint cached_page = 0xFFFFFFFFu;
  ulong cached_page_base = 0u;

  for (uint ki = k_beg + sg; ki < k_end; ki += INK2_MTP_ATTEND_SGS) {
    device const bfloat *kr;
    device const bfloat *vr;
    if (ki < ctx_len) {
      uint pos = ctx_lo + ki;
      if (p.page_shift) {
        uint p_idx = pos >> p.page_shift;
        if (p_idx != cached_page) {
          cached_page = p_idx;
          cached_page_base = page_addrs[p_idx];
        }
        ulong kv_off = ulong(pos & page_mask) * INK2_MTP_KV_DIM +
                       ulong(kh) * INK2_MTP_HEAD_DIM + d_base;
        kr = (device const bfloat *)(cached_page_base + p.k_slice_off) + kv_off;
        vr = (device const bfloat *)(cached_page_base + p.v_slice_off) + kv_off;
      } else {
        uint slot = p.ring_rows ? (pos % p.ring_rows) : pos;
        ulong kv_off =
            ulong(slot) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM + d_base;
        kr = k_ctx + kv_off;
        vr = v_ctx + kv_off;
      }
    } else {
      uint bi = ki - ctx_len;
      ulong kv_off =
          ulong(bi) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM + d_base;
      kr = k_blk + kv_off;
      vr = v_blk + kv_off;
    }
    float4 kv = float4(float(kr[0]), float(kr[1]), float(kr[2]), float(kr[3]));
    float4 vv = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
    for (uint g = 0u; g < INK2_MTP_GQA; g++) {
      float score = simd_sum(dot(qv[g], kv));
      float mn = max(m[g], score);
      float alpha = (l[g] > 0.0f) ? exp(m[g] - mn) : 0.0f;
      float beta = exp(score - mn);
      ov[g] = ov[g] * alpha + vv * beta;
      l[g] = l[g] * alpha + beta;
      m[g] = mn;
    }
  }

  threadgroup float sm_m[INK2_MTP_GQA][INK2_MTP_ATTEND_SGS];
  threadgroup float sm_l[INK2_MTP_GQA][INK2_MTP_ATTEND_SGS];
  threadgroup float4 sm_o[INK2_MTP_GQA][INK2_MTP_ATTEND_SGS][INK2_MTP_SIMD_WIDTH];
  for (uint g = 0u; g < INK2_MTP_GQA; g++) {
    if (lane == 0) {
      sm_m[g][sg] = m[g];
      sm_l[g][sg] = l[g];
    }
    sm_o[g][sg][lane] = ov[g];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < INK2_MTP_GQA) {
    uint g = sg;
    uint h = kh * INK2_MTP_GQA + g;
    float mmax = -INFINITY;
    for (uint s = 0u; s < INK2_MTP_ATTEND_SGS; s++) {
      if (sm_l[g][s] > 0.0f) mmax = max(mmax, sm_m[g][s]);
    }
    float lsum = 0.0f;
    float4 osum = float4(0.0f);
    for (uint s = 0u; s < INK2_MTP_ATTEND_SGS; s++) {
      float ls = sm_l[g][s];
      if (ls > 0.0f) {
        float w = exp(sm_m[g][s] - mmax);
        lsum += ls * w;
        osum += sm_o[g][s][lane] * w;
      }
    }
    device float *dst =
        part_out + ((ulong(r) * INK2_MTP_HEADS + h) * p.part_stride + part) *
                       INK2_MTP_PART_FLOATS;
    dst[d_base + 0u] = osum.x;
    dst[d_base + 1u] = osum.y;
    dst[d_base + 2u] = osum.z;
    dst[d_base + 3u] = osum.w;
    if (lane == 0) {
      dst[INK2_MTP_HEAD_DIM] = mmax;
      dst[INK2_MTP_HEAD_DIM + 1u] = lsum;
    }
  }
}

// Noncausal FlashDecoding attention partition over packed FP8 E4M3 context KV
// [ctx_lo, pos0) followed by BF16 draft block rows [0, block).
// Grid: (8, nparts, block), TG: (128, 1, 1).
kernel void ink2_mtp_attend_part_fp8(
    device const bfloat *q_blk [[buffer(0)]],
    device const uchar *k_ctx [[buffer(1)]],
    device const uchar *v_ctx [[buffer(2)]],
    device const bfloat *k_blk [[buffer(3)]],
    device const bfloat *v_blk [[buffer(4)]],
    device float *part_out [[buffer(5)]],
    constant Ink2MtpAttendParam &p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint kh = tg.x;
  uint part = tg.y;
  uint r = tg.z;
  uint ctx_lo = (p.window > 0u && p.pos0 > p.window) ? (p.pos0 - p.window) : 0u;
  uint ctx_len = p.pos0 - ctx_lo;
  uint total_k = ctx_len + p.block;
  uint per = (total_k + p.nparts - 1u) / p.nparts;
  uint k_beg = part * per;
  uint k_end = min(total_k, k_beg + per);

  uint d_base = lane * INK2_MTP_VEC4_LANES;
  float4 qv[INK2_MTP_GQA];
  float m[INK2_MTP_GQA];
  float l[INK2_MTP_GQA];
  float4 ov[INK2_MTP_GQA];
  for (uint g = 0u; g < INK2_MTP_GQA; g++) {
    uint h = kh * INK2_MTP_GQA + g;
    device const bfloat *qr =
        q_blk + ulong(r) * INK2_MTP_Q_DIM + ulong(h) * INK2_MTP_HEAD_DIM + d_base;
    qv[g] = float4(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])) *
            INK2_MTP_ATTN_SCALE;
    m[g] = -INFINITY;
    l[g] = 0.0f;
    ov[g] = float4(0.0f);
  }

  device const ulong *page_addrs = p.page_shift ? (device const ulong *)k_ctx : nullptr;
  uint page_mask = p.page_shift ? ((1u << p.page_shift) - 1u) : 0u;
  uint cached_page = 0xFFFFFFFFu;
  ulong cached_page_base = 0u;

  for (uint ki = k_beg + sg; ki < k_end; ki += INK2_MTP_ATTEND_SGS) {
    float4 kv;
    float4 vv;
    if (ki < ctx_len) {
      uint pos = ctx_lo + ki;
      device const uchar *krow;
      device const uchar *vrow;
      if (p.page_shift) {
        uint p_idx = pos >> p.page_shift;
        if (p_idx != cached_page) {
          cached_page = p_idx;
          cached_page_base = page_addrs[p_idx];
        }
        ulong row_off = ulong(pos & page_mask) * INK2_FP8_KV_ROW_BYTES;
        krow = (device const uchar *)(cached_page_base + p.k_slice_off) + row_off;
        vrow = (device const uchar *)(cached_page_base + p.v_slice_off) + row_off;
      } else {
        uint slot = p.ring_rows ? (pos % p.ring_rows) : pos;
        ulong row_off = ulong(slot) * INK2_FP8_KV_ROW_BYTES;
        krow = k_ctx + row_off;
        vrow = v_ctx + row_off;
      }
      float ksc = float(((device const half *)(krow + INK2_FP8_KV_SCALES_OFF))[kh]);
      float vsc = float(((device const half *)(vrow + INK2_FP8_KV_SCALES_OFF))[kh]);
      kv = fp8x4(((device const uint *)(krow + ulong(kh) * INK2_MTP_HEAD_DIM))[lane]) * ksc;
      vv = fp8x4(((device const uint *)(vrow + ulong(kh) * INK2_MTP_HEAD_DIM))[lane]) * vsc;
    } else {
      uint bi = ki - ctx_len;
      ulong kv_off =
          ulong(bi) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM + d_base;
      device const bfloat *kr = k_blk + kv_off;
      device const bfloat *vr = v_blk + kv_off;
      kv = float4(float(kr[0]), float(kr[1]), float(kr[2]), float(kr[3]));
      vv = float4(float(vr[0]), float(vr[1]), float(vr[2]), float(vr[3]));
    }
    for (uint g = 0u; g < INK2_MTP_GQA; g++) {
      float score = simd_sum(dot(qv[g], kv));
      float mn = max(m[g], score);
      float alpha = (l[g] > 0.0f) ? exp(m[g] - mn) : 0.0f;
      float beta = exp(score - mn);
      ov[g] = ov[g] * alpha + vv * beta;
      l[g] = l[g] * alpha + beta;
      m[g] = mn;
    }
  }

  threadgroup float sm_m[INK2_MTP_GQA][INK2_MTP_ATTEND_SGS];
  threadgroup float sm_l[INK2_MTP_GQA][INK2_MTP_ATTEND_SGS];
  threadgroup float4 sm_o[INK2_MTP_GQA][INK2_MTP_ATTEND_SGS][INK2_MTP_SIMD_WIDTH];
  for (uint g = 0u; g < INK2_MTP_GQA; g++) {
    if (lane == 0) {
      sm_m[g][sg] = m[g];
      sm_l[g][sg] = l[g];
    }
    sm_o[g][sg][lane] = ov[g];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < INK2_MTP_GQA) {
    uint g = sg;
    uint h = kh * INK2_MTP_GQA + g;
    float mmax = -INFINITY;
    for (uint s = 0u; s < INK2_MTP_ATTEND_SGS; s++) {
      if (sm_l[g][s] > 0.0f) mmax = max(mmax, sm_m[g][s]);
    }
    float lsum = 0.0f;
    float4 osum = float4(0.0f);
    for (uint s = 0u; s < INK2_MTP_ATTEND_SGS; s++) {
      float ls = sm_l[g][s];
      if (ls > 0.0f) {
        float w = exp(sm_m[g][s] - mmax);
        lsum += ls * w;
        osum += sm_o[g][s][lane] * w;
      }
    }
    device float *dst =
        part_out + ((ulong(r) * INK2_MTP_HEADS + h) * p.part_stride + part) *
                       INK2_MTP_PART_FLOATS;
    dst[d_base + 0u] = osum.x;
    dst[d_base + 1u] = osum.y;
    dst[d_base + 2u] = osum.z;
    dst[d_base + 3u] = osum.w;
    if (lane == 0) {
      dst[INK2_MTP_HEAD_DIM] = mmax;
      dst[INK2_MTP_HEAD_DIM + 1u] = lsum;
    }
  }
}

// Combines FlashDecoding attention partitions into attn_out [block, 3072].
// Grid: (24, block, 1), TG: (32, 1, 1).
kernel void ink2_mtp_attend_combine(
    device const float *part_in [[buffer(0)]],
    device float *attn_out [[buffer(1)]],
    constant Ink2MtpAttendParam &p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint h = tg.x;
  uint r = tg.y;
  uint d_base = lane * INK2_MTP_VEC4_LANES;
  device const float *base =
      part_in + (ulong(r) * INK2_MTP_HEADS + h) * p.part_stride *
                    INK2_MTP_PART_FLOATS;
  float mmax = -INFINITY;
  for (uint i = 0u; i < p.nparts; i++) {
    device const float *pi = base + ulong(i) * INK2_MTP_PART_FLOATS;
    if (pi[INK2_MTP_HEAD_DIM + 1u] > 0.0f) {
      mmax = max(mmax, pi[INK2_MTP_HEAD_DIM]);
    }
  }
  float lsum = 0.0f;
  float4 osum = float4(0.0f);
  for (uint i = 0u; i < p.nparts; i++) {
    device const float *pi = base + ulong(i) * INK2_MTP_PART_FLOATS;
    float lp = pi[INK2_MTP_HEAD_DIM + 1u];
    if (lp > 0.0f) {
      float w = exp(pi[INK2_MTP_HEAD_DIM] - mmax);
      lsum += lp * w;
      osum += float4(pi[d_base + 0u], pi[d_base + 1u], pi[d_base + 2u],
                     pi[d_base + 3u]) *
              w;
    }
  }
  float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
  device float *dst =
      attn_out + ulong(r) * INK2_MTP_Q_DIM + ulong(h) * INK2_MTP_HEAD_DIM +
      d_base;
  dst[0] = osum.x * inv;
  dst[1] = osum.y * inv;
  dst[2] = osum.z * inv;
  dst[3] = osum.w * inv;
}

// Standard SwiGLU activation: out[i] = silu(gate[i]) * up[i].
kernel void ink2_mtp_swiglu(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= count) return;
  float g = gate[gid];
  out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

// Assembles the 5120-element Markov RNN input [state, markov_w1[prev], h[i],
// f_rnn[(pos0 - 1) % frnn_ring]] for draft slot step_idx (1..7).
// Grid: (ceil(5120 / 256), 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_markov_concat(
    device const float *state [[buffer(0)]],
    device const ushort *markov_w1 [[buffer(1)]],
    device const int *tok_buf [[buffer(2)]],
    device const float *h_block [[buffer(3)]],
    device const float *frnn_ring [[buffer(4)]],
    device float *joint [[buffer(5)]],
    constant Ink2MtpMarkovParam &p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  uint r2 = 2u * p.rank;
  uint total = r2 + 2u * p.dim;
  if (gid >= total) return;
  if (gid < p.rank) {
    joint[gid] = (p.step_idx == 1u) ? 0.0f : state[gid];
  } else if (gid < r2) {
    int prev = tok_buf[p.step_idx - 1u];
    uint off = gid - p.rank;
    joint[gid] = ink2_mtp_bf16_to_f32(markov_w1[ulong(prev) * p.rank + off]);
  } else if (gid < r2 + p.dim) {
    uint off = gid - r2;
    joint[gid] = h_block[ulong(p.step_idx) * p.dim + off];
  } else {
    uint off = gid - (r2 + p.dim);
    uint slot = (p.pos0 - 1u) % p.frnn_ring;
    joint[gid] = frnn_ring[ulong(slot) * p.dim + off];
  }
}

// Applies the Markov GRU recurrence: splits proj + bias into (c0, c1, c2),
// updates state = cand + gate * (state - cand), and writes latent = tanh(c2).
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_markov_gru(
    device const float *proj [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device float *state [[buffer(2)]],
    device float *latent [[buffer(3)]],
    constant Ink2MtpMarkovParam &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid >= p.rank) return;
  float c0 = proj[tid] + bias[tid];
  float c1 = proj[p.rank + tid] + bias[p.rank + tid];
  float c2 = proj[2u * p.rank + tid] + bias[2u * p.rank + tid];
  float gate = 1.0f / (1.0f + exp(-c0));
  float cand = tanh(c1);
  float prev_s = (p.step_idx == 1u) ? 0.0f : state[tid];
  state[tid] = cand + gate * (prev_s - cand);
  latent[tid] = tanh(c2);
}

// Adds the Markov correction and hidden_out bias to draft slot h[step_idx] so
// a single unembed matvec computes base + bias logits identically.
// Grid: (ceil(dim / 256), 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_markov_add(
    device const float *h_block [[buffer(0)]],
    device const float *corr [[buffer(1)]],
    device const float *hidden_bias [[buffer(2)]],
    device float *h_eff [[buffer(3)]],
    constant Ink2MtpMarkovParam &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.dim) return;
  h_eff[gid] =
      h_block[ulong(p.step_idx) * p.dim + gid] + corr[gid] + hidden_bias[gid];
}

// One threadgroup's winning (softcapped logit, token id) pair.
struct Ink2MtpArgmaxPair {
  float val;
  int idx;
};

// Parameters for fused unembed + softcap + first-maximum argmax.
struct Ink2MtpUnembedParam {
  uint vocab;
  uint k;
  float cap;
};

// Constants for fused unembed argmax (8 simdgroups x 4 rows = 32 rows per TG).
constant uint INK2_MTP_UNEMBED_ROWS_PER_SG = 4u;
constant uint INK2_MTP_UNEMBED_SGS = 8u;
constant uint INK2_MTP_UNEMBED_BF16_PER_U4 = 8u;

// Fused BF16 unembed + softcap + threadgroup first-maximum argmax (stage 1).
// Eliminates writing 200k FP32 logits to DRAM and the separate softcap pass.
// Grid: (ceil(vocab / 32), 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_unembed_argmax_part(
    device const ushort *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device Ink2MtpArgmaxPair *part_max [[buffer(2)]],
    constant Ink2MtpUnembedParam &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint row = (tg * INK2_MTP_UNEMBED_SGS + sg) * INK2_MTP_UNEMBED_ROWS_PER_SG;
  uint chunks = p.k / INK2_MTP_UNEMBED_BF16_PER_U4;
  float4 acc = float4(0.0f);
  if (row < p.vocab) {
    uint valid_rows = min(INK2_MTP_UNEMBED_ROWS_PER_SG, p.vocab - row);
    device const uint4 *wr = (device const uint4 *)(w + ulong(row) * p.k);
    device const float4 *xr = (device const float4 *)x;
    if (valid_rows == INK2_MTP_UNEMBED_ROWS_PER_SG) {
      for (uint c = lane; c < chunks; c += INK2_MTP_SIMD_WIDTH) {
        float4 x0 = xr[2u * c];
        float4 x1 = xr[2u * c + 1u];
#pragma unroll
        for (uint r = 0u; r < INK2_MTP_UNEMBED_ROWS_PER_SG; r++) {
          uint4 q = wr[r * chunks + c];
          float4 d = bf16x4(q.xy) * x0 + bf16x4(q.zw) * x1;
          acc[r] += d.x + d.y + d.z + d.w;
        }
      }
    } else {
      for (uint c = lane; c < chunks; c += INK2_MTP_SIMD_WIDTH) {
        float4 x0 = xr[2u * c];
        float4 x1 = xr[2u * c + 1u];
        for (uint r = 0u; r < valid_rows; r++) {
          uint4 q = wr[r * chunks + c];
          float4 d = bf16x4(q.xy) * x0 + bf16x4(q.zw) * x1;
          acc[r] += d.x + d.y + d.z + d.w;
        }
      }
    }
  }
  acc = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z),
               simd_sum(acc.w));

  threadgroup float sm_v[INK2_MTP_UNEMBED_SGS];
  threadgroup int sm_i[INK2_MTP_UNEMBED_SGS];
  if (lane == 0u) {
    float bv = -INFINITY;
    int bi = int(p.vocab);
    float inv_cap = 1.0f / p.cap;
    for (uint r = 0u; r < INK2_MTP_UNEMBED_ROWS_PER_SG; r++) {
      uint id = row + r;
      if (id < p.vocab) {
        float v = p.cap * tanh(acc[r] * inv_cap);
        if (v > bv || (v == bv && int(id) < bi)) {
          bv = v;
          bi = int(id);
        }
      }
    }
    sm_v[sg] = bv;
    sm_i[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float bv = sm_v[0];
    int bi = sm_i[0];
    for (uint s = 1u; s < INK2_MTP_UNEMBED_SGS; s++) {
      if (sm_v[s] > bv || (sm_v[s] == bv && sm_i[s] < bi)) {
        bv = sm_v[s];
        bi = sm_i[s];
      }
    }
    part_max[tg] = Ink2MtpArgmaxPair{bv, bi};
  }
}

// Reduces stage-1 threadgroup argmax pairs to one winning token id (stage 2).
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_unembed_argmax_final(
    device const Ink2MtpArgmaxPair *part_max [[buffer(0)]],
    device int *out_tok [[buffer(1)]],
    constant uint &nparts [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (uint i = tid; i < nparts; i += INK2_MTP_ROW_THREADS) {
    Ink2MtpArgmaxPair cur = part_max[i];
    if (cur.val > bv || (cur.val == bv && cur.idx < bi)) {
      bv = cur.val;
      bi = cur.idx;
    }
  }
  for (uint off = INK2_MTP_SIMD_WIDTH / 2u; off > 0u; off >>= 1u) {
    float ov = simd_shuffle_xor(bv, off);
    int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  threadgroup float sm_v[INK2_MTP_ROW_SGS];
  threadgroup int sm_i[INK2_MTP_ROW_SGS];
  if (lane == 0u) {
    sm_v[sg] = bv;
    sm_i[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fbv = sm_v[0];
    int fbi = sm_i[0];
    for (uint s = 1u; s < INK2_MTP_ROW_SGS; s++) {
      if (sm_v[s] > fbv || (sm_v[s] == fbv && sm_i[s] < fbi)) {
        fbv = sm_v[s];
        fbi = sm_i[s];
      }
    }
    out_tok[0] = fbi;
  }
}

// Shared-KV noncausal FlashDecoding partition for block-8 drafting (BF16 KV).
// Groups all 6 threadgroups (3 GQA heads x 2 4-row halves) sharing one (kv_h,
// part) adjacently in tg.x so they hit the same KV partition in L2 cache.
// Grid: (48, nparts, 1), TG: (128, 1, 1).
kernel void ink2_mtp_attend_part_block(
    device const bfloat *q_blk [[buffer(0)]],
    device const bfloat *k_ctx [[buffer(1)]],
    device const bfloat *v_ctx [[buffer(2)]],
    device const bfloat *k_blk [[buffer(3)]],
    device const bfloat *v_blk [[buffer(4)]],
    device float *part_out [[buffer(5)]],
    constant Ink2MtpAttendParam &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TILES_PER_KH = INK2_MTP_GQA * INK2_MTP_ATTEND_ROW_HALVES;
  uint tile = tg.x;
  uint kh = tile / TILES_PER_KH;
  uint rem = tile - kh * TILES_PER_KH;
  uint g = rem / INK2_MTP_ATTEND_ROW_HALVES;
  uint half_r = rem - g * INK2_MTP_ATTEND_ROW_HALVES;
  uint h = kh * INK2_MTP_GQA + g;
  uint r0 = half_r * INK2_MTP_ATTEND_BLOCK_ROWS;
  if (r0 >= p.block) return;
  uint nr = min(INK2_MTP_ATTEND_BLOCK_ROWS, p.block - r0);

  uint part = tg.y;
  uint ctx_lo = (p.window > 0u && p.pos0 > p.window) ? (p.pos0 - p.window) : 0u;
  uint ctx_len = p.pos0 - ctx_lo;
  uint total_k = ctx_len + p.block;
  uint per = (total_k + p.nparts - 1u) / p.nparts;
  uint k_beg = part * per;
  uint k_end = min(total_k, k_beg + per);

  float scale_log2 = INK2_MTP_ATTN_SCALE * M_LOG2E_F;
  float4 qv[INK2_MTP_ATTEND_BLOCK_ROWS];
  float m[INK2_MTP_ATTEND_BLOCK_ROWS];
  float l[INK2_MTP_ATTEND_BLOCK_ROWS];
  float4 ov[INK2_MTP_ATTEND_BLOCK_ROWS];
  for (uint ri = 0u; ri < INK2_MTP_ATTEND_BLOCK_ROWS; ri++) {
    if (ri < nr) {
      device const bfloat4 *qp =
          (device const bfloat4 *)(q_blk + ulong(r0 + ri) * INK2_MTP_Q_DIM +
                                   ulong(h) * INK2_MTP_HEAD_DIM);
      qv[ri] = float4(qp[lane]) * scale_log2;
    } else {
      qv[ri] = float4(0.0f);
    }
    m[ri] = -INFINITY;
    l[ri] = 0.0f;
    ov[ri] = float4(0.0f);
  }

  device const ulong *page_addrs = p.page_shift ? (device const ulong *)k_ctx : nullptr;
  uint page_mask = p.page_shift ? ((1u << p.page_shift) - 1u) : 0u;
  uint cached_page = 0xFFFFFFFFu;
  ulong cached_page_base = 0u;

  for (uint ki = k_beg + sg; ki < k_end; ki += INK2_MTP_ATTEND_SGS) {
    device const bfloat4 *kr;
    device const bfloat4 *vr;
    if (ki < ctx_len) {
      uint pos = ctx_lo + ki;
      if (p.page_shift) {
        uint p_idx = pos >> p.page_shift;
        if (p_idx != cached_page) {
          cached_page = p_idx;
          cached_page_base = page_addrs[p_idx];
        }
        ulong kv_off = ulong(pos & page_mask) * INK2_MTP_KV_DIM +
                       ulong(kh) * INK2_MTP_HEAD_DIM;
        kr = (device const bfloat4 *)((device const bfloat *)(cached_page_base + p.k_slice_off) + kv_off);
        vr = (device const bfloat4 *)((device const bfloat *)(cached_page_base + p.v_slice_off) + kv_off);
      } else {
        uint slot = p.ring_rows ? (pos % p.ring_rows) : pos;
        ulong kv_off = ulong(slot) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM;
        kr = (device const bfloat4 *)(k_ctx + kv_off);
        vr = (device const bfloat4 *)(v_ctx + kv_off);
      }
    } else {
      uint bi = ki - ctx_len;
      ulong kv_off = ulong(bi) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM;
      kr = (device const bfloat4 *)(k_blk + kv_off);
      vr = (device const bfloat4 *)(v_blk + kv_off);
    }
    float4 kv = float4(kr[lane]);
    float4 vv = float4(vr[lane]);
#pragma unroll
    for (uint ri = 0u; ri < INK2_MTP_ATTEND_BLOCK_ROWS; ri++) {
      if (ri < nr) {
        float score = simd_sum(dot(qv[ri], kv));
        float mn = max(m[ri], score);
        float alpha = (l[ri] > 0.0f) ? exp2(m[ri] - mn) : 0.0f;
        float beta = exp2(score - mn);
        ov[ri] = ov[ri] * alpha + vv * beta;
        l[ri] = l[ri] * alpha + beta;
        m[ri] = mn;
      }
    }
  }

  threadgroup float sm_m[INK2_MTP_ATTEND_BLOCK_ROWS][INK2_MTP_ATTEND_SGS];
  threadgroup float sm_l[INK2_MTP_ATTEND_BLOCK_ROWS][INK2_MTP_ATTEND_SGS];
  threadgroup float4 sm_o[INK2_MTP_ATTEND_BLOCK_ROWS][INK2_MTP_ATTEND_SGS][INK2_MTP_SIMD_WIDTH];
  for (uint ri = 0u; ri < INK2_MTP_ATTEND_BLOCK_ROWS; ri++) {
    if (lane == 0u) {
      sm_m[ri][sg] = m[ri];
      sm_l[ri][sg] = l[ri];
    }
    sm_o[ri][sg][lane] = ov[ri];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < nr) {
    uint ri = sg;
    float mmax = -INFINITY;
    for (uint s = 0u; s < INK2_MTP_ATTEND_SGS; s++) {
      if (sm_l[ri][s] > 0.0f) mmax = max(mmax, sm_m[ri][s]);
    }
    float lsum = 0.0f;
    float4 osum = float4(0.0f);
    for (uint s = 0u; s < INK2_MTP_ATTEND_SGS; s++) {
      float ls = sm_l[ri][s];
      if (ls > 0.0f) {
        float w = exp2(sm_m[ri][s] - mmax);
        lsum += ls * w;
        osum += sm_o[ri][s][lane] * w;
      }
    }
    device float *dst =
        part_out + ((ulong(r0 + ri) * INK2_MTP_HEADS + h) * p.part_stride + part) *
                       INK2_MTP_PART_FLOATS;
    ((device float4 *)dst)[lane] = osum;
    if (lane == 0u) {
      dst[INK2_MTP_HEAD_DIM] = (mmax > -INFINITY) ? (mmax * M_LN2_F) : -INFINITY;
      dst[INK2_MTP_HEAD_DIM + 1u] = lsum;
    }
  }
}

// Shared-KV noncausal FlashDecoding partition for block-8 drafting (FP8 KV).
// Grid: (48, nparts, 1), TG: (128, 1, 1).
kernel void ink2_mtp_attend_part_fp8_block(
    device const bfloat *q_blk [[buffer(0)]],
    device const uchar *k_ctx [[buffer(1)]],
    device const uchar *v_ctx [[buffer(2)]],
    device const bfloat *k_blk [[buffer(3)]],
    device const bfloat *v_blk [[buffer(4)]],
    device float *part_out [[buffer(5)]],
    constant Ink2MtpAttendParam &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TILES_PER_KH = INK2_MTP_GQA * INK2_MTP_ATTEND_ROW_HALVES;
  uint tile = tg.x;
  uint kh = tile / TILES_PER_KH;
  uint rem = tile - kh * TILES_PER_KH;
  uint g = rem / INK2_MTP_ATTEND_ROW_HALVES;
  uint half_r = rem - g * INK2_MTP_ATTEND_ROW_HALVES;
  uint h = kh * INK2_MTP_GQA + g;
  uint r0 = half_r * INK2_MTP_ATTEND_BLOCK_ROWS;
  if (r0 >= p.block) return;
  uint nr = min(INK2_MTP_ATTEND_BLOCK_ROWS, p.block - r0);

  uint part = tg.y;
  uint ctx_lo = (p.window > 0u && p.pos0 > p.window) ? (p.pos0 - p.window) : 0u;
  uint ctx_len = p.pos0 - ctx_lo;
  uint total_k = ctx_len + p.block;
  uint per = (total_k + p.nparts - 1u) / p.nparts;
  uint k_beg = part * per;
  uint k_end = min(total_k, k_beg + per);

  float scale_log2 = INK2_MTP_ATTN_SCALE * M_LOG2E_F;
  float4 qv[INK2_MTP_ATTEND_BLOCK_ROWS];
  float m[INK2_MTP_ATTEND_BLOCK_ROWS];
  float l[INK2_MTP_ATTEND_BLOCK_ROWS];
  float4 ov[INK2_MTP_ATTEND_BLOCK_ROWS];
  for (uint ri = 0u; ri < INK2_MTP_ATTEND_BLOCK_ROWS; ri++) {
    if (ri < nr) {
      device const bfloat4 *qp =
          (device const bfloat4 *)(q_blk + ulong(r0 + ri) * INK2_MTP_Q_DIM +
                                   ulong(h) * INK2_MTP_HEAD_DIM);
      qv[ri] = float4(qp[lane]) * scale_log2;
    } else {
      qv[ri] = float4(0.0f);
    }
    m[ri] = -INFINITY;
    l[ri] = 0.0f;
    ov[ri] = float4(0.0f);
  }

  device const ulong *page_addrs = p.page_shift ? (device const ulong *)k_ctx : nullptr;
  uint page_mask = p.page_shift ? ((1u << p.page_shift) - 1u) : 0u;
  uint cached_page = 0xFFFFFFFFu;
  ulong cached_page_base = 0u;

  for (uint ki = k_beg + sg; ki < k_end; ki += INK2_MTP_ATTEND_SGS) {
    float4 kv;
    float4 vv;
    if (ki < ctx_len) {
      uint pos = ctx_lo + ki;
      device const uchar *krow;
      device const uchar *vrow;
      if (p.page_shift) {
        uint p_idx = pos >> p.page_shift;
        if (p_idx != cached_page) {
          cached_page = p_idx;
          cached_page_base = page_addrs[p_idx];
        }
        ulong row_off = ulong(pos & page_mask) * INK2_FP8_KV_ROW_BYTES;
        krow = (device const uchar *)(cached_page_base + p.k_slice_off) + row_off;
        vrow = (device const uchar *)(cached_page_base + p.v_slice_off) + row_off;
      } else {
        uint slot = p.ring_rows ? (pos % p.ring_rows) : pos;
        ulong row_off = ulong(slot) * INK2_FP8_KV_ROW_BYTES;
        krow = k_ctx + row_off;
        vrow = v_ctx + row_off;
      }
      float ksc = float(((device const half *)(krow + INK2_FP8_KV_SCALES_OFF))[kh]);
      float vsc = float(((device const half *)(vrow + INK2_FP8_KV_SCALES_OFF))[kh]);
      kv = fp8x4(((device const uint *)(krow + ulong(kh) * INK2_MTP_HEAD_DIM))[lane]) * ksc;
      vv = fp8x4(((device const uint *)(vrow + ulong(kh) * INK2_MTP_HEAD_DIM))[lane]) * vsc;
    } else {
      uint bi = ki - ctx_len;
      ulong kv_off = ulong(bi) * INK2_MTP_KV_DIM + ulong(kh) * INK2_MTP_HEAD_DIM;
      kv = float4(((device const bfloat4 *)(k_blk + kv_off))[lane]);
      vv = float4(((device const bfloat4 *)(v_blk + kv_off))[lane]);
    }
#pragma unroll
    for (uint ri = 0u; ri < INK2_MTP_ATTEND_BLOCK_ROWS; ri++) {
      if (ri < nr) {
        float score = simd_sum(dot(qv[ri], kv));
        float mn = max(m[ri], score);
        float alpha = (l[ri] > 0.0f) ? exp2(m[ri] - mn) : 0.0f;
        float beta = exp2(score - mn);
        ov[ri] = ov[ri] * alpha + vv * beta;
        l[ri] = l[ri] * alpha + beta;
        m[ri] = mn;
      }
    }
  }

  threadgroup float sm_m[INK2_MTP_ATTEND_BLOCK_ROWS][INK2_MTP_ATTEND_SGS];
  threadgroup float sm_l[INK2_MTP_ATTEND_BLOCK_ROWS][INK2_MTP_ATTEND_SGS];
  threadgroup float4 sm_o[INK2_MTP_ATTEND_BLOCK_ROWS][INK2_MTP_ATTEND_SGS][INK2_MTP_SIMD_WIDTH];
  for (uint ri = 0u; ri < INK2_MTP_ATTEND_BLOCK_ROWS; ri++) {
    if (lane == 0u) {
      sm_m[ri][sg] = m[ri];
      sm_l[ri][sg] = l[ri];
    }
    sm_o[ri][sg][lane] = ov[ri];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < nr) {
    uint ri = sg;
    float mmax = -INFINITY;
    for (uint s = 0u; s < INK2_MTP_ATTEND_SGS; s++) {
      if (sm_l[ri][s] > 0.0f) mmax = max(mmax, sm_m[ri][s]);
    }
    float lsum = 0.0f;
    float4 osum = float4(0.0f);
    for (uint s = 0u; s < INK2_MTP_ATTEND_SGS; s++) {
      float ls = sm_l[ri][s];
      if (ls > 0.0f) {
        float w = exp2(sm_m[ri][s] - mmax);
        lsum += ls * w;
        osum += sm_o[ri][s][lane] * w;
      }
    }
    device float *dst =
        part_out + ((ulong(r0 + ri) * INK2_MTP_HEADS + h) * p.part_stride + part) *
                       INK2_MTP_PART_FLOATS;
    ((device float4 *)dst)[lane] = osum;
    if (lane == 0u) {
      dst[INK2_MTP_HEAD_DIM] = (mmax > -INFINITY) ? (mmax * M_LN2_F) : -INFINITY;
      dst[INK2_MTP_HEAD_DIM + 1u] = lsum;
    }
  }
}

// Parameters for building factored Markov unembed table U = unembed_w @ hidden_out.
struct Ink2MtpBuildMarkovParam {
  uint vocab;
  uint dim;
  uint rank;
};

// Precomputes U = unembed_w [vocab, dim] @ hidden_out [dim, 256] on the GPU
// matrix units, storing row L2 norms in u_norm and unit-normalized FP16 rows
// in u_unit (entries strictly in [-1, 1], preventing FP16 overflow).
// Grid: (ceil(vocab / 16), 1, 1), TG: (128, 1, 1).
kernel void ink2_mtp_build_markov_unembed(
    device const bfloat *unembed_w [[buffer(0)]],
    device const bfloat *hidden_out [[buffer(1)]],
    device half *u_unit [[buffer(2)]],
    device float *u_norm [[buffer(3)]],
    constant Ink2MtpBuildMarkovParam &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint row0 = tg * INK2_MTP_BUILD_M;
  if (row0 >= p.vocab) return;

  constexpr auto desc = matmul2d_descriptor(
      INK2_MTP_BUILD_M, INK2_MTP_BUILD_N, INK2_MTP_BUILD_K, false, false, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<INK2_MTP_BUILD_SGS>> op;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tu(
      (device bfloat *)unembed_w, dextents<int32_t, 2>(p.dim, p.vocab));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> th(
      (device bfloat *)hidden_out, dextents<int32_t, 2>(p.rank, p.dim));

  auto c0 = op.get_destination_cooperative_tensor<decltype(tu.slice(0, 0)),
                                                  decltype(th.slice(0, 0)), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(tu.slice(0, 0)),
                                                  decltype(th.slice(0, 0)), float>();
  for (uint16_t i = 0; i < c0.get_capacity(); i++) {
    if (c0.is_valid_element(i)) {
      c0[i] = 0.0f;
      c1[i] = 0.0f;
    }
  }

  for (uint k0 = 0u; k0 < p.dim; k0 += INK2_MTP_BUILD_K) {
    auto a = tu.slice(k0, row0);
    auto b0 = th.slice(0u, k0);
    auto b1 = th.slice(INK2_MTP_BUILD_N, k0);
    op.run(a, b0, c0);
    op.run(a, b1, c1);
  }

  threadgroup float sm0[INK2_MTP_BUILD_M * INK2_MTP_BUILD_N];
  threadgroup float sm1[INK2_MTP_BUILD_M * INK2_MTP_BUILD_N];
  tensor<threadgroup float, extents<int32_t, INK2_MTP_BUILD_N, INK2_MTP_BUILD_M>, tensor_inline>
      t0(sm0, extents<int32_t, INK2_MTP_BUILD_N, INK2_MTP_BUILD_M>());
  tensor<threadgroup float, extents<int32_t, INK2_MTP_BUILD_N, INK2_MTP_BUILD_M>, tensor_inline>
      t1(sm1, extents<int32_t, INK2_MTP_BUILD_N, INK2_MTP_BUILD_M>());
  c0.store(t0);
  c1.store(t1);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = sg; r < INK2_MTP_BUILD_M; r += INK2_MTP_BUILD_SGS) {
    uint v = row0 + r;
    if (v >= p.vocab) break;
    float4 a = ((threadgroup const float4 *)(sm0 + r * INK2_MTP_BUILD_N))[lane];
    float4 b = ((threadgroup const float4 *)(sm1 + r * INK2_MTP_BUILD_N))[lane];
    float s2 = simd_sum(dot(a, a) + dot(b, b));
    float norm = sqrt(s2);
    if (lane == 0u) u_norm[v] = norm;
    float inv = (norm > 0.0f) ? (1.0f / norm) : 0.0f;
    device half *dst = u_unit + ulong(v) * p.rank;
    ((device half4 *)dst)[lane] = half4(a * inv);
    ((device half4 *)(dst + INK2_MTP_BUILD_N))[lane] = half4(b * inv);
  }
}

// Adds hidden_bias to draft slots h_final[1..n] into h_base[0..n-1].
// Grid: (ceil(n * dim / 256), 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_h_add_bias(
    device const float *h_final [[buffer(0)]],
    device const float *hidden_bias [[buffer(1)]],
    device float *h_base [[buffer(2)]],
    constant uint2 &n_dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  uint total = n_dim.x * n_dim.y;
  if (gid >= total) return;
  uint s = gid / n_dim.y;
  uint d = gid - s * n_dim.y;
  h_base[gid] = h_final[ulong(s + 1u) * n_dim.y + d] + hidden_bias[d];
}

// Parameters for batched base unembed + per-TG argmax over steps 1..m (m <= 7).
struct Ink2MtpBaseUnembedParam {
  uint m;
  uint vocab;
  uint k;
  uint nparts;
};

// Computes base_logits[s, v] = dot(unembed_w[v], h_base[s]) for s = 0..m-1
// (2 <= m <= 7) in a single pass over unembed_w, emitting per-TG argmax pairs
// for each step so Cauchy-Schwarz pruning starts from a tight lower bound.
// Grid: (ceil(vocab / 32), 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_base_unembed_part(
    device const ushort *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *base_logits [[buffer(2)]],
    device Ink2MtpArgmaxPair *part_max [[buffer(3)]],
    constant Ink2MtpBaseUnembedParam &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint row = (tg * INK2_MTP_UNEMBED_SGS + sg) * INK2_MTP_UNEMBED_ROWS_PER_SG;
  uint chunks = p.k / INK2_MTP_UNEMBED_BF16_PER_U4;
  uint valid_rows = (row < p.vocab) ? min(INK2_MTP_UNEMBED_ROWS_PER_SG, p.vocab - row) : 0u;
  device const uint4 *wr = (device const uint4 *)(w + ulong(row) * p.k);

  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0;
  if (valid_rows > 0u) {
    device const float4 *xr0 = (device const float4 *)x;
    device const float4 *xr1 = (device const float4 *)(x + ulong(1u) * p.k);
    device const float4 *xr2 = (device const float4 *)(x + ulong(2u) * p.k);
    device const float4 *xr3 = (device const float4 *)(x + ulong(3u) * p.k);
    device const float4 *xr4 = (device const float4 *)(x + ulong(4u) * p.k);
    device const float4 *xr5 = (device const float4 *)(x + ulong(5u) * p.k);
    device const float4 *xr6 = (device const float4 *)(x + ulong(6u) * p.k);
    for (uint c = lane; c < chunks; c += INK2_MTP_SIMD_WIDTH) {
      uint4 q[4];
      if (valid_rows == INK2_MTP_UNEMBED_ROWS_PER_SG) {
#pragma unroll
        for (uint r = 0u; r < 4u; r++) q[r] = wr[r * chunks + c];
      } else {
        for (uint r = 0u; r < 4u; r++) q[r] = (r < valid_rows) ? wr[r * chunks + c] : uint4(0);
      }
      float4 x00 = xr0[2u * c], x01 = xr0[2u * c + 1u];
      float4 x10 = xr1[2u * c], x11 = xr1[2u * c + 1u];
      float4 x20 = (p.m > 2u) ? xr2[2u * c] : float4(0.0f);
      float4 x21 = (p.m > 2u) ? xr2[2u * c + 1u] : float4(0.0f);
      float4 x30 = (p.m > 3u) ? xr3[2u * c] : float4(0.0f);
      float4 x31 = (p.m > 3u) ? xr3[2u * c + 1u] : float4(0.0f);
#pragma unroll
      for (uint r = 0u; r < 4u; r++) {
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
      if (p.m > 4u) {
        float4 x40 = xr4[2u * c], x41 = xr4[2u * c + 1u];
        float4 x50 = (p.m > 5u) ? xr5[2u * c] : float4(0.0f);
        float4 x51 = (p.m > 5u) ? xr5[2u * c + 1u] : float4(0.0f);
        float4 x60 = (p.m > 6u) ? xr6[2u * c] : float4(0.0f);
        float4 x61 = (p.m > 6u) ? xr6[2u * c + 1u] : float4(0.0f);
#pragma unroll
        for (uint r = 0u; r < 4u; r++) {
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
        }
      }
    }
  }

  threadgroup float sm_v[INK2_MTP_MAX_STEPS][INK2_MTP_UNEMBED_SGS];
  threadgroup int sm_i[INK2_MTP_MAX_STEPS][INK2_MTP_UNEMBED_SGS];
#define INK2_BASE_EMIT(s_idx, av)                                                      \
  {                                                                                    \
    float4 sv = float4(simd_sum(av.x), simd_sum(av.y), simd_sum(av.z), simd_sum(av.w));\
    if (lane < valid_rows)                                                             \
      base_logits[ulong(s_idx) * p.vocab + row + lane] = sv[lane];                     \
    if (lane == 0u) {                                                                  \
      float bv = -INFINITY;                                                            \
      int bi = int(p.vocab);                                                           \
      for (uint r = 0u; r < valid_rows; r++) {                                         \
        uint id = row + r;                                                             \
        if (sv[r] > bv || (sv[r] == bv && int(id) < bi)) {                             \
          bv = sv[r];                                                                  \
          bi = int(id);                                                                \
        }                                                                              \
      }                                                                                \
      sm_v[s_idx][sg] = bv;                                                            \
      sm_i[s_idx][sg] = bi;                                                            \
    }                                                                                  \
  }
  INK2_BASE_EMIT(0u, a0);
  INK2_BASE_EMIT(1u, a1);
  if (p.m > 2u) INK2_BASE_EMIT(2u, a2);
  if (p.m > 3u) INK2_BASE_EMIT(3u, a3);
  if (p.m > 4u) INK2_BASE_EMIT(4u, a4);
  if (p.m > 5u) INK2_BASE_EMIT(5u, a5);
  if (p.m > 6u) INK2_BASE_EMIT(6u, a6);
#undef INK2_BASE_EMIT

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.m) {
    float bv = sm_v[tid][0];
    int bi = sm_i[tid][0];
    for (uint s = 1u; s < INK2_MTP_UNEMBED_SGS; s++) {
      if (sm_v[tid][s] > bv || (sm_v[tid][s] == bv && sm_i[tid][s] < bi)) {
        bv = sm_v[tid][s];
        bi = sm_i[tid][s];
      }
    }
    part_max[ulong(tid) * p.nparts + tg] = Ink2MtpArgmaxPair{bv, bi};
  }
}

// Reduces per-TG base argmax pairs across all m steps into best_base_id[0..m-1].
// Grid: (m, 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_base_argmax_final(
    device const Ink2MtpArgmaxPair *part_max [[buffer(0)]],
    device int *best_base_id [[buffer(1)]],
    constant uint &nparts [[buffer(2)]],
    uint step [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  device const Ink2MtpArgmaxPair *src = part_max + ulong(step) * nparts;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (uint i = tid; i < nparts; i += INK2_MTP_ROW_THREADS) {
    Ink2MtpArgmaxPair cur = src[i];
    if (cur.val > bv || (cur.val == bv && cur.idx < bi)) {
      bv = cur.val;
      bi = cur.idx;
    }
  }
  for (uint off = INK2_MTP_SIMD_WIDTH / 2u; off > 0u; off >>= 1u) {
    float ov = simd_shuffle_xor(bv, off);
    int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  threadgroup float sm_v[INK2_MTP_ROW_SGS];
  threadgroup int sm_i[INK2_MTP_ROW_SGS];
  if (lane == 0u) {
    sm_v[sg] = bv;
    sm_i[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fbv = sm_v[0];
    int fbi = sm_i[0];
    for (uint s = 1u; s < INK2_MTP_ROW_SGS; s++) {
      if (sm_v[s] > fbv || (sm_v[s] == fbv && sm_i[s] < fbi)) {
        fbv = sm_v[s];
        fbi = sm_i[s];
      }
    }
    best_base_id[step] = fbi;
  }
}

// Parameters for split static/dynamic Markov RNN projection kernels.
struct Ink2MtpRnnParam {
  uint steps;
  uint step_idx;
  uint pos0;
  uint frnn_ring;
  uint dim;
  uint rank;
  uint rnn_out;
  uint rnn_in;
};

// Precomputes the static contribution of rnn_proj across all n draft steps:
// proj_static[s, row] = rnn_bias[row] + rnn_proj[row, 2*rank+dim..] @ frnn +
//                       rnn_proj[row, 2*rank..2*rank+dim) @ h_final[s + 1].
// Uses split = 2 (16 rows per TG, 48 TGs for rnn_out = 768).
// Grid: (ceil(rnn_out / 16), 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_rnn_static(
    device const ushort *rnn_proj [[buffer(0)]],
    device const float *rnn_bias [[buffer(1)]],
    device const float *h_final [[buffer(2)]],
    device const float *frnn_ring [[buffer(3)]],
    device float *proj_static [[buffer(4)]],
    constant Ink2MtpRnnParam &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SPLIT = 2u;
  constexpr uint ROWS_PER_SG = 4u;
  constexpr uint GROUPS_PER_TG = INK2_MTP_ROW_SGS / SPLIT;
  uint grp = sg / SPLIT;
  uint sub = sg & 1u;
  uint row = (tg * GROUPS_PER_TG + grp) * ROWS_PER_SG;
  uint chunks_in = p.rnn_in / INK2_MTP_UNEMBED_BF16_PER_U4;
  uint chunks_dim = p.dim / INK2_MTP_UNEMBED_BF16_PER_U4;
  uint h_col0 = (2u * p.rank) / INK2_MTP_UNEMBED_BF16_PER_U4;
  uint f_col0 = (2u * p.rank + p.dim) / INK2_MTP_UNEMBED_BF16_PER_U4;

  float4 af = 0;
  float4 ah0 = 0, ah1 = 0, ah2 = 0, ah3 = 0, ah4 = 0, ah5 = 0, ah6 = 0;
  if (row < p.rnn_out) {
    device const uint4 *wr = (device const uint4 *)(rnn_proj + ulong(row) * p.rnn_in);
    uint slot = (p.pos0 - 1u) % p.frnn_ring;
    device const float4 *fr = (device const float4 *)(frnn_ring + ulong(slot) * p.dim);
    for (uint c = sub * INK2_MTP_SIMD_WIDTH + lane; c < chunks_dim;
         c += SPLIT * INK2_MTP_SIMD_WIDTH) {
      float4 f0 = fr[2u * c], f1 = fr[2u * c + 1u];
#pragma unroll
      for (uint r = 0u; r < ROWS_PER_SG; r++) {
        uint4 q = wr[r * chunks_in + f_col0 + c];
        float4 d = bf16x4(q.xy) * f0 + bf16x4(q.zw) * f1;
        af[r] += d.x + d.y + d.z + d.w;
      }
    }

    device const float4 *xh0 = (device const float4 *)(h_final + ulong(1u) * p.dim);
    device const float4 *xh1 = (device const float4 *)(h_final + ulong(2u) * p.dim);
    device const float4 *xh2 = (device const float4 *)(h_final + ulong(3u) * p.dim);
    device const float4 *xh3 = (device const float4 *)(h_final + ulong(4u) * p.dim);
    device const float4 *xh4 = (device const float4 *)(h_final + ulong(5u) * p.dim);
    device const float4 *xh5 = (device const float4 *)(h_final + ulong(6u) * p.dim);
    device const float4 *xh6 = (device const float4 *)(h_final + ulong(7u) * p.dim);
    for (uint c = sub * INK2_MTP_SIMD_WIDTH + lane; c < chunks_dim;
         c += SPLIT * INK2_MTP_SIMD_WIDTH) {
      uint4 q[ROWS_PER_SG];
#pragma unroll
      for (uint r = 0u; r < ROWS_PER_SG; r++) q[r] = wr[r * chunks_in + h_col0 + c];
      float4 x00 = xh0[2u * c], x01 = xh0[2u * c + 1u];
      float4 x10 = (p.steps > 1u) ? xh1[2u * c] : float4(0.0f);
      float4 x11 = (p.steps > 1u) ? xh1[2u * c + 1u] : float4(0.0f);
      float4 x20 = (p.steps > 2u) ? xh2[2u * c] : float4(0.0f);
      float4 x21 = (p.steps > 2u) ? xh2[2u * c + 1u] : float4(0.0f);
      float4 x30 = (p.steps > 3u) ? xh3[2u * c] : float4(0.0f);
      float4 x31 = (p.steps > 3u) ? xh3[2u * c + 1u] : float4(0.0f);
#pragma unroll
      for (uint r = 0u; r < ROWS_PER_SG; r++) {
        float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
        float4 d0 = w0 * x00 + w1v * x01;
        ah0[r] += d0.x + d0.y + d0.z + d0.w;
        if (p.steps > 1u) {
          float4 d1 = w0 * x10 + w1v * x11;
          ah1[r] += d1.x + d1.y + d1.z + d1.w;
        }
        if (p.steps > 2u) {
          float4 d2 = w0 * x20 + w1v * x21;
          ah2[r] += d2.x + d2.y + d2.z + d2.w;
        }
        if (p.steps > 3u) {
          float4 d3 = w0 * x30 + w1v * x31;
          ah3[r] += d3.x + d3.y + d3.z + d3.w;
        }
      }
      if (p.steps > 4u) {
        float4 x40 = xh4[2u * c], x41 = xh4[2u * c + 1u];
        float4 x50 = (p.steps > 5u) ? xh5[2u * c] : float4(0.0f);
        float4 x51 = (p.steps > 5u) ? xh5[2u * c + 1u] : float4(0.0f);
        float4 x60 = (p.steps > 6u) ? xh6[2u * c] : float4(0.0f);
        float4 x61 = (p.steps > 6u) ? xh6[2u * c + 1u] : float4(0.0f);
#pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; r++) {
          float4 w0 = bf16x4(q[r].xy), w1v = bf16x4(q[r].zw);
          float4 d4 = w0 * x40 + w1v * x41;
          ah4[r] += d4.x + d4.y + d4.z + d4.w;
          if (p.steps > 5u) {
            float4 d5 = w0 * x50 + w1v * x51;
            ah5[r] += d5.x + d5.y + d5.z + d5.w;
          }
          if (p.steps > 6u) {
            float4 d6 = w0 * x60 + w1v * x61;
            ah6[r] += d6.x + d6.y + d6.z + d6.w;
          }
        }
      }
    }
  }

  threadgroup float4 part[INK2_MTP_MAX_STEPS][INK2_MTP_ROW_SGS];
  af = float4(simd_sum(af.x), simd_sum(af.y), simd_sum(af.z), simd_sum(af.w));
#define INK2_RNN_ST_RED(idx, av)                                                       \
  {                                                                                    \
    av = float4(simd_sum(av.x), simd_sum(av.y), simd_sum(av.z), simd_sum(av.w)) + af;  \
    if (lane == 0u) part[idx][sg] = av;                                                \
  }
  INK2_RNN_ST_RED(0u, ah0);
  if (p.steps > 1u) INK2_RNN_ST_RED(1u, ah1);
  if (p.steps > 2u) INK2_RNN_ST_RED(2u, ah2);
  if (p.steps > 3u) INK2_RNN_ST_RED(3u, ah3);
  if (p.steps > 4u) INK2_RNN_ST_RED(4u, ah4);
  if (p.steps > 5u) INK2_RNN_ST_RED(5u, ah5);
  if (p.steps > 6u) INK2_RNN_ST_RED(6u, ah6);
#undef INK2_RNN_ST_RED

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sub != 0u || lane >= ROWS_PER_SG || row + lane >= p.rnn_out) return;
  float bias_v = rnn_bias[row + lane];
  for (uint s = 0u; s < p.steps; s++) {
    float4 tot = part[s][sg] + part[s][sg + 1u];
    proj_static[ulong(s) * p.rnn_out + row + lane] = tot[lane] + bias_v;
  }
}

// Computes the dynamic 512-column Markov RNN projection for step_idx (1..7)
// and adds proj_static[step_idx - 1]: sub-sg 0 handles rnn_state (0..255,
// skipped on step 1) and sub-sg 1 handles markov_w1[prev_tok] (256..511),
// 1 uint4 chunk per lane with zero inner loop.
// Grid: (ceil(rnn_out / 16), 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_rnn_dyn(
    device const ushort *rnn_proj [[buffer(0)]],
    device const float *rnn_state [[buffer(1)]],
    device const ushort *markov_w1 [[buffer(2)]],
    device const int *tok_buf [[buffer(3)]],
    device const float *proj_static [[buffer(4)]],
    device float *proj_out [[buffer(5)]],
    constant Ink2MtpRnnParam &p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SPLIT = 2u;
  constexpr uint ROWS_PER_SG = 4u;
  constexpr uint GROUPS_PER_TG = INK2_MTP_ROW_SGS / SPLIT;
  uint grp = sg / SPLIT;
  uint sub = sg & 1u;
  uint row = (tg * GROUPS_PER_TG + grp) * ROWS_PER_SG;
  uint chunks_in = p.rnn_in / INK2_MTP_UNEMBED_BF16_PER_U4;

  float4 acc = 0.0f;
  if (row < p.rnn_out) {
    device const uint4 *wr = (device const uint4 *)(rnn_proj + ulong(row) * p.rnn_in);
    if (sub == 0u) {
      if (p.step_idx > 1u) {
        device const float4 *sr = (device const float4 *)rnn_state;
        float4 x0 = sr[2u * lane], x1 = sr[2u * lane + 1u];
#pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; r++) {
          uint4 q = wr[r * chunks_in + lane];
          float4 d = bf16x4(q.xy) * x0 + bf16x4(q.zw) * x1;
          acc[r] = d.x + d.y + d.z + d.w;
        }
      }
    } else {
      int prev = tok_buf[p.step_idx - 1u];
      uint4 mq = ((device const uint4 *)(markov_w1 + ulong(prev) * p.rank))[lane];
      float4 x0 = bf16x4(mq.xy), x1 = bf16x4(mq.zw);
      uint col = INK2_MTP_SIMD_WIDTH + lane;
#pragma unroll
      for (uint r = 0u; r < ROWS_PER_SG; r++) {
        uint4 q = wr[r * chunks_in + col];
        float4 d = bf16x4(q.xy) * x0 + bf16x4(q.zw) * x1;
        acc[r] = d.x + d.y + d.z + d.w;
      }
    }
  }

  acc = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
  threadgroup float4 part[INK2_MTP_ROW_SGS];
  if (lane == 0u) part[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sub == 0u && lane < ROWS_PER_SG && row + lane < p.rnn_out) {
    float4 tot = part[sg] + part[sg + 1u];
    proj_out[row + lane] =
        tot[lane] + proj_static[ulong(p.step_idx - 1u) * p.rnn_out + row + lane];
  }
}

// Parameters for ink2_mtp_markov_gru_bound and ink2_mtp_markov_argmax_part.
struct Ink2MtpMarkovArgmaxParam {
  uint step_idx;
  uint vocab;
  uint rank;
  float cap;
};

// Runs the Markov GRU update (with bias already folded into proj), computes
// ||latent||_2, and evaluates the exact raw logit on best_base_id[step_idx - 1]
// to seed Cauchy-Schwarz vocabulary pruning.
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_markov_gru_bound(
    device const float *proj [[buffer(0)]],
    device float *state [[buffer(1)]],
    device float *latent [[buffer(2)]],
    device const float *base_logits [[buffer(3)]],
    device const int *best_base_id [[buffer(4)]],
    device const half *u_unit [[buffer(5)]],
    device const float *u_norm [[buffer(6)]],
    device float *step_bound [[buffer(7)]],
    constant Ink2MtpMarkovArgmaxParam &p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  float c0 = proj[tid];
  float c1 = proj[p.rank + tid];
  float c2 = proj[2u * p.rank + tid];
  float gate = 1.0f / (1.0f + exp(-c0));
  float cand = tanh(c1);
  float prev_s = (p.step_idx == 1u) ? 0.0f : state[tid];
  state[tid] = cand + gate * (prev_s - cand);
  float lat = tanh(c2);
  latent[tid] = lat;

  int best_id = best_base_id[p.step_idx - 1u];
  float uval = float(u_unit[ulong(best_id) * p.rank + tid]);
  float l2 = simd_sum(lat * lat);
  float dp = simd_sum(uval * lat);
  threadgroup float sm_l2[INK2_MTP_ROW_SGS];
  threadgroup float sm_dp[INK2_MTP_ROW_SGS];
  if (lane == 0u) {
    sm_l2[sg] = l2;
    sm_dp[sg] = dp;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float tot_l2 = (lane < INK2_MTP_ROW_SGS) ? sm_l2[lane] : 0.0f;
    float tot_dp = (lane < INK2_MTP_ROW_SGS) ? sm_dp[lane] : 0.0f;
    tot_l2 = simd_sum(tot_l2);
    tot_dp = simd_sum(tot_dp);
    if (lane == 0u) {
      float base_v = base_logits[ulong(p.step_idx - 1u) * p.vocab + ulong(best_id)];
      float lb = base_v + u_norm[best_id] * tot_dp;
      step_bound[0] = lb;
      step_bound[1] = sqrt(tot_l2);
    }
  }
}

// Evaluates exact Markov-corrected argmax over vocabulary rows using
// Cauchy-Schwarz pruning on u_norm[v] * ||latent||_2 against step_bound[0].
// Rows below the provable bound skip reading u_unit[v] completely with zero
// simdgroup divergence.
// Grid: (ceil(vocab / 32), 1, 1), TG: (256, 1, 1).
kernel void ink2_mtp_markov_argmax_part(
    device const float *base_logits [[buffer(0)]],
    device const half *u_unit [[buffer(1)]],
    device const float *u_norm [[buffer(2)]],
    device const float *latent [[buffer(3)]],
    device const float *step_bound [[buffer(4)]],
    device Ink2MtpArgmaxPair *part_max [[buffer(5)]],
    constant Ink2MtpMarkovArgmaxParam &p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float lat[INK2_MTP_MARKOV_RANK];
  lat[tid] = latent[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float raw_lb = step_bound[0];
  float lat_norm = step_bound[1];
  bool can_prune = isfinite(raw_lb) && (raw_lb <= INK2_MTP_SOFTCAP_SAFE_MAX);
  float bound_mul = lat_norm * INK2_MTP_CAUCHY_MARGIN;
  float inv_cap = 1.0f / p.cap;

  float4 l0 = ((threadgroup const float4 *)lat)[2u * lane];
  float4 l1 = ((threadgroup const float4 *)lat)[2u * lane + 1u];

  uint row0 = (tg * INK2_MTP_UNEMBED_SGS + sg) * INK2_MTP_UNEMBED_ROWS_PER_SG;
  ulong step_off = ulong(p.step_idx - 1u) * p.vocab;
  float bv = -INFINITY;
  int bi = int(p.vocab);
  for (uint r = 0u; r < INK2_MTP_UNEMBED_ROWS_PER_SG; r++) {
    uint id = row0 + r;
    if (id >= p.vocab) break;
    float b = base_logits[step_off + id];
    float un = u_norm[id];
    if (can_prune && (b + un * bound_mul + INK2_MTP_CAUCHY_SLACK < raw_lb))
      continue;
    uint4 q = ((device const uint4 *)(u_unit + ulong(id) * p.rank))[lane];
    half4 h0 = as_type<half4>(q.xy);
    half4 h1 = as_type<half4>(q.zw);
    float d = dot(float4(h0), l0) + dot(float4(h1), l1);
    float corr = simd_sum(d) * un;
    if (lane == 0u) {
      float v = p.cap * tanh((b + corr) * inv_cap);
      if (v > bv || (v == bv && int(id) < bi)) {
        bv = v;
        bi = int(id);
      }
    }
  }

  threadgroup float sm_v[INK2_MTP_UNEMBED_SGS];
  threadgroup int sm_i[INK2_MTP_UNEMBED_SGS];
  if (lane == 0u) {
    sm_v[sg] = bv;
    sm_i[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fbv = sm_v[0];
    int fbi = sm_i[0];
    for (uint s = 1u; s < INK2_MTP_UNEMBED_SGS; s++) {
      if (sm_v[s] > fbv || (sm_v[s] == fbv && sm_i[s] < fbi)) {
        fbv = sm_v[s];
        fbi = sm_i[s];
      }
    }
    part_max[tg] = Ink2MtpArgmaxPair{fbv, fbi};
  }
}
