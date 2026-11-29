#include "engine/sampling.h"
#include "base/error.h"
#include "platform/threads.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

int sampler_is_valid(const Sampler *s) {
  return isfinite(s->temperature) && s->temperature >= 0 &&
         isfinite(s->top_p) && s->top_p >= 0 && s->top_p <= 1 && s->top_k >= 0;
}

void sampler_set_seed(Sampler *s, uint64_t seed) {
  for (int i = 0; i < 3; i++) s->seed[i] = (unsigned short)(seed >> (16 * i));
}

int sample_greedy(const float *logits, int count) {
  if (count <= 1) return 0;
#if defined(__aarch64__)
  // Match scalar strict '>' semantics (lowest index on ties, index 0 on NaN)
  // using 16-wide NEON comparison-select.
  if (count >= 16) {
    float32x4_t m0 = vdupq_n_f32(logits[0]);
    float32x4_t m1 = m0, m2 = m0, m3 = m0;
    int i = 0;
    for (; i + 16 <= count; i += 16) {
      float32x4_t v0 = vld1q_f32(logits + i);
      float32x4_t v1 = vld1q_f32(logits + i + 4);
      float32x4_t v2 = vld1q_f32(logits + i + 8);
      float32x4_t v3 = vld1q_f32(logits + i + 12);
      m0 = vbslq_f32(vcgtq_f32(v0, m0), v0, m0);
      m1 = vbslq_f32(vcgtq_f32(v1, m1), v1, m1);
      m2 = vbslq_f32(vcgtq_f32(v2, m2), v2, m2);
      m3 = vbslq_f32(vcgtq_f32(v3, m3), v3, m3);
    }
    m0 = vbslq_f32(vcgtq_f32(m1, m0), m1, m0);
    m2 = vbslq_f32(vcgtq_f32(m3, m2), m3, m2);
    m0 = vbslq_f32(vcgtq_f32(m2, m0), m2, m0);
    float lanes[4];
    vst1q_f32(lanes, m0);
    float best_v = lanes[0];
    for (int k = 1; k < 4; k++)
      if (lanes[k] > best_v) best_v = lanes[k];
    for (; i < count; i++)
      if (logits[i] > best_v) best_v = logits[i];
    if (isnan(best_v)) return 0;
    float32x4_t target = vdupq_n_f32(best_v);
    i = 0;
    for (; i + 16 <= count; i += 16) {
      uint32x4_t c0 = vceqq_f32(vld1q_f32(logits + i), target);
      uint32x4_t c1 = vceqq_f32(vld1q_f32(logits + i + 4), target);
      uint32x4_t c2 = vceqq_f32(vld1q_f32(logits + i + 8), target);
      uint32x4_t c3 = vceqq_f32(vld1q_f32(logits + i + 12), target);
      uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
      if (vmaxvq_u32(any)) {
        for (int k = 0; k < 16; k++)
          if (logits[i + k] == best_v) return i + k;
      }
    }
    for (; i < count; i++)
      if (logits[i] == best_v) return i;
    return 0;
  }
#endif
  int best = 0;
  for (int i = 0; i < count; i++) {
    if (logits[i] > logits[best]) best = i;
  }
  return best;
}

// Minimum vocabulary size before parallelizing softmax exponentials across
// worker threads.
static constexpr int PARALLEL_EXP_MIN = 16384;

// Number of chunks for parallel softmax exponentials.
static constexpr size_t EXP_CHUNKS = 8;

// Number of binary order-of-magnitude buckets used to bound nucleus mass.
static constexpr int NUCLEUS_ORDERS = 64;

// Parameters for parallel evaluation of exp((logits[i] - max_logit) / temp).
typedef struct {
  // Input logits array.
  const float *logits;
  // Output unnormalized probability array.
  double *out;
  // Maximum logit subtracted for numerical stability.
  double max_logit;
  // Sampling temperature divisor.
  double temperature;
  // Total vocabulary length.
  int count;
} ExpTask;

// Evaluates exact double-precision exponentials for one chunk of the
// vocabulary.
static void eval_exp_chunk(void *ctx, size_t chunk) {
  const ExpTask *t = ctx;
  int lo = (int)((size_t)t->count * chunk / EXP_CHUNKS);
  int hi = (int)((size_t)t->count * (chunk + 1) / EXP_CHUNKS);
  for (int i = lo; i < hi; i++)
    t->out[i] = exp(((double)t->logits[i] - t->max_logit) / t->temperature);
}

// The workspace grows to the largest vocabulary sampled.
static double *probability, *target_probability;
static int *order, *order_moved, room;
static uint64_t *rank_key, *rank_key_moved;

static void make_room(int count) {
  if (count <= room) return;
  free(probability), free(target_probability), free(order), free(order_moved),
      free(rank_key), free(rank_key_moved);
  probability = xmalloc((size_t)count * sizeof *probability);
  target_probability = xmalloc((size_t)count * sizeof *target_probability);
  order = xmalloc((size_t)count * sizeof *order);
  order_moved = xmalloc((size_t)count * sizeof *order_moved);
  rank_key = xmalloc((size_t)count * sizeof *rank_key);
  rank_key_moved = xmalloc((size_t)count * sizeof *rank_key_moved);
  room = count;
}

// Whether token a ranks before token b: the higher logit, then the lower id.
static int ranks_before(const float *logits, int a, int b) {
  return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
}

typedef struct {
  int best, count, ranked;
  double sum;
} Distribution;

// Sorts order[0..n), tokens with positive probabilities in increasing id
// order, as a full sort ranks them (the higher probability, then the lower
// id): a stable radix sort of the probabilities' bits, eight at a time from
// the lowest, keeps equal probabilities in id order. A positive double's bits
// order it as its value does; their complement orders it from the highest.
static void rank_by_probability(int n) {
  int *ids = order, *moved = order_moved;
  uint64_t *key = rank_key, *key_moved = rank_key_moved;
  for (int i = 0; i < n; i++) {
    uint64_t bits;
    memcpy(&bits, &probability[ids[i]], sizeof bits);
    key[i] = ~bits;
  }
  for (int shift = 0; shift < 64 && n > 1; shift += 8) {
    int start[257] = {0};
    for (int i = 0; i < n; i++) start[(key[i] >> shift & 255) + 1]++;
    if (start[(key[0] >> shift & 255) + 1] == n)
      continue;  // one value of this digit: nothing moves
    for (int d = 0; d < 256; d++) start[d + 1] += start[d];
    for (int i = 0; i < n; i++) {
      int at = start[key[i] >> shift & 255]++;
      key_moved[at] = key[i], moved[at] = ids[i];
    }
    uint64_t *k = key;
    key = key_moved, key_moved = k;
    int *m = ids;
    ids = moved, moved = m;
  }
  if (ids != order) memcpy(order, ids, (size_t)n * sizeof *order);
}

// The tokens that top-p may keep (probability[] holds every token's and mass[]
// holds their sums by binary order of magnitude), in order[] as a full sort of
// every token with a positive probability ranks them (the higher probability,
// then the lower id); returns their count. Every token below a probability
// bound ranks after every token at or above it, so sorting only those at or
// above the bound gives the full sort's first tokens. The bound is the power of
// two at which mass[] first reaches the threshold, lowered by one more order of
// magnitude because the nucleus sums them in another order. If the sorted
// tokens still do not reach the threshold, every token is sorted.
static int nucleus(int count, double threshold,
                   const double mass[NUCLEUS_ORDERS]) {
  double held = 0;
  int last = NUCLEUS_ORDERS;
  for (int e = 0; e < NUCLEUS_ORDERS && last == NUCLEUS_ORDERS; e++)
    if ((held += mass[e]) >= threshold) last = e;
  if (last + 1 < NUCLEUS_ORDERS - 1) {
    double bound = ldexp(1, -(last + 1));
    int n = 0;
    for (int i = 0; i < count; i++)
      if (probability[i] >= bound) order[n++] = i;
    rank_by_probability(n);
    double kept = 0;
    int k = 0;
    do kept += probability[order[k++]];
    while (k < n && kept < threshold);
    if (kept >= threshold) return n;
  }
  int n = 0;
  for (int i = 0; i < count; i++)
    if (probability[i] > 0) order[n++] = i;
  rank_by_probability(n);
  return n;
}

// Keeps the tokens within top-k and top-p, with probabilities that are not
// normalized.
static Distribution distribution(const float *logits, int count,
                                 const Sampler *s) {
  int best = sample_greedy(logits, count);
  make_room(count);
  if (s->top_p == 0 && isfinite(logits[best])) {
    probability[best] = 1.0;
    order[0] = best;
    return (Distribution){best, 1, 1, 1.0};
  }
  int n = count, ranked = 0;
  double sum = 0;
  if (s->top_k > 0 && s->top_k < count) {
    int k = s->top_k;
    n = 0;
    for (int i = 0; i < count; i++) {
      if (n == k && !ranks_before(logits, i, order[k - 1])) continue;
      int at = n < k ? n++ : k - 1;
      for (; at > 0 && ranks_before(logits, i, order[at - 1]); at--)
        order[at] = order[at - 1];
      order[at] = i;
    }
    for (int i = 0; i < n; i++) {
      int t = order[i];
      probability[t] = exp(((double)logits[t] - logits[best]) / s->temperature);
      sum += probability[t];
    }
    ranked = 1;
  } else {
    double max_logit = logits[best];
    if (count >= PARALLEL_EXP_MIN) {
      ExpTask task = {logits, probability, max_logit, s->temperature, count};
      threads_apply(EXP_CHUNKS, THREADS_INTERACTIVE, &task, eval_exp_chunk);
    } else {
      for (int i = 0; i < count; i++)
        probability[i] = exp(((double)logits[i] - max_logit) / s->temperature);
    }
    if (s->top_p < 1) {
      double mass[NUCLEUS_ORDERS] = {0};
      for (int i = 0; i < count; i++) {
        double p = probability[i];
        sum += p;
        uint64_t bits;
        memcpy(&bits, &p, sizeof bits);
        int e = 1023 - (int)(bits >> 52 & 0x7ff);
        mass[e <= 0 ? 0 : e < NUCLEUS_ORDERS ? e : NUCLEUS_ORDERS - 1] += p;
      }
      n = nucleus(count, s->top_p * sum, mass);
      ranked = 1;
    } else {
      for (int i = 0; i < count; i++) sum += probability[i];
    }
  }
  if (ranked) {
    double kept = 0, threshold = s->top_p * sum;
    int k = 0;
    do kept += probability[order[k++]];
    while (k < n && kept < threshold);
    n = k;
    sum = kept;
  }
  return (Distribution){best, n, ranked, sum};
}

static int draw(Distribution d, Sampler *s) {
  double r = erand48(s->seed) * d.sum;
  int last = d.best;
  for (int i = 0; i < d.count; i++) {
    int token = d.ranked ? order[i] : i;
    if (probability[token] == 0) continue;
    last = token;
    if (r < probability[token]) return token;
    r -= probability[token];
  }
  return last;
}

static void copy_distribution(Distribution d, int count, double *out) {
  if (d.ranked) {
    memset(out, 0, (size_t)count * sizeof *out);
    for (int i = 0; i < d.count; i++)
      out[order[i]] = probability[order[i]] / d.sum;
  } else
    for (int i = 0; i < count; i++) out[i] = probability[i] / d.sum;
}

int sample_token(const float *logits, int count, Sampler *s) {
  if (s->temperature == 0) return sample_greedy(logits, count);
  return draw(distribution(logits, count, s), s);
}

int sample_proposal(const float *logits, int count, Sampler *s, double *out) {
  if (s->temperature == 0) return sample_greedy(logits, count);
  Distribution d = distribution(logits, count, s);
  copy_distribution(d, count, out);
  return draw(d, s);
}

// Drafts from a deterministic source: sampling from the target and keeping
// the matching drafts preserves its distribution and random stream. The
// sample that does not match is already the next token, drawn once.
int sample_verify_drafts(const float *logits, int count, const int *drafts,
                         int ndraft, int (*stop)(int token), Sampler *s,
                         int *accepted) {
  int n = 0;
  for (;;) {
    int next = sample_token(logits + (size_t)n * count, count, s);
    if (n == ndraft || (stop && stop(next)) || next != drafts[n]) {
      *accepted = n;
      return next;
    }
    n++;
  }
}

// The proposals were drawn from q with draws of their own.
int sample_verify_sampled_drafts(const float *logits, int count,
                                 const int *drafts, int ndraft, const double *q,
                                 int (*stop)(int token), Sampler *s,
                                 int *accepted) {
  if (!q || s->temperature == 0)
    return sample_verify_drafts(logits, count, drafts, ndraft, stop, s,
                                accepted);
  for (int i = 0; i < ndraft; i++) {
    Distribution p = distribution(logits + (size_t)i * count, count, s);
    copy_distribution(p, count, target_probability);
    const double *proposal = q + (size_t)i * count;
    int token = drafts[i];
    if (erand48(s->seed) * proposal[token] < target_probability[token]) {
      if (stop && stop(token)) {
        *accepted = i;
        return token;
      }
      continue;
    }
    double sum = 0;
    for (int t = 0; t < count; t++) {
      probability[t] = fmax(0, target_probability[t] - proposal[t]);
      sum += probability[t];
    }
    *accepted = i;
    return draw((Distribution){p.best, count, 0, sum}, s);
  }
  *accepted = ndraft;
  return sample_token(logits + (size_t)ndraft * count, count, s);
}
