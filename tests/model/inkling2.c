#include "check.h"
#include "base/clock.h"
#include "base/error.h"
#include "eremite.h"
#include "platform/image.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Live checkpoint test for thinkingmachines/Inkling-2-Mini:
// 1. Verifies first-step logits and 30-token greedy completion against the
//    published B200 reference from Hugging Face transformers PR #51050.
// 2. Verifies prefill-vs-stepwise-decode agreement, batched multi-state decode
//    agreement, snapshot take/restore + state_copy fork equivalence, and
//    speculative verify/accept equivalence.
// 3. Reports measured prefill and single-stream decode speeds.
//
// usage: model-inkling2 CHECKPOINT [--fp8-kv]

// Context capacity, memory limit, greedy check length and timing steps.
static constexpr int CONTEXT = 4096;
static constexpr size_t STATE_IDENTITY_BYTES = 32;
static constexpr double MEMORY_GB = 32.0;
static constexpr double RESERVE_GB = 2.0;
static constexpr int GOLDEN_STEPS = 30;
static constexpr int GOLDEN_LOGIT_COUNT = 5;
static constexpr int BENCH_PROMPT_TOKENS = 512;
static constexpr int BENCH_DECODE_STEPS = 32;
static constexpr int MAX_TOKENS = 1024;
static constexpr int BATCH_M = 2;
static constexpr int MTP_DRAFTS = 7;
static constexpr int BENCH_MTP_STEPS = 256;
static constexpr double MIN_MTP_KEPT_PER_PASS = 1.5;

// Tolerances matching Hugging Face PR #51050 (atol=1.5 for 48-visit looped MoE
// BF16 cross-hardware and cross-schedule comparisons) and bit-exact snapshot
// equivalence.
static constexpr float GOLDEN_LOGIT_TOL = 1.5f;
static constexpr float EQUIV_TOL = 1.5f;
static constexpr float EXACT_TOL = 1e-5f;

// Golden first-step logits[:5] and 30-token greedy completion from
// tests/models/inkling2_loop/test_modeling_inkling2_loop.py (HF PR #51050).
static const float GOLDEN_LOGITS[GOLDEN_LOGIT_COUNT] = {
    -12.755271f, -11.535194f, -16.171505f, -17.790428f, -19.750546f};
static const char GOLDEN_PROMPT[] =
    "<|message_system|><|content_text|>Thinking effort level: 0"
    "<|end_message|><|message_user|><|content_text|>"
    "Explain in one sentence why the sky is usually blue.<|end_message|>";
static const char GOLDEN_COMPLETION[] =
    "<|message_model|><|content_thinking|>The user asks for one sentence "
    "explanation why sky is usually blue. Need answer concise. Need ensure "
    "accuracy: Rayleigh scattering: shorter blue";
static const char IMAGE_PROMPT[] =
    "<|message_system|><|content_text|>Thinking effort level: 0"
    "<|end_message|><|message_user|><|content_image|><|unused_200054|>"
    "<|end_message|><|message_user|><|content_text|>"
    "What color is this image? Answer in one word.<|end_message|>";
static constexpr int IMAGE_SIDE = 160;
static constexpr int IMAGE_GEN_STEPS = 48;

// Returns whether haystack contains needle case-insensitively.
static int contains_ci(const char *haystack, const char *needle) {
  size_t nlen = strlen(needle);
  for (const char *p = haystack; *p; p++) {
    size_t k = 0;
    while (k < nlen &&
           tolower((unsigned char)p[k]) == tolower((unsigned char)needle[k]))
      k++;
    if (k == nlen) return 1;
  }
  return 0;
}

// Returns the token ID with the largest logit.
static int32_t argmax(const float *logits, int vocab) {
  int32_t best = 0;
  for (int i = 1; i < vocab; i++)
    if (logits[i] > logits[best]) best = i;
  return best;
}

// Returns the maximum absolute difference between two logit vectors.
static float max_abs_diff(const float *a, const float *b, int n) {
  float worst = 0.0f;
  for (int i = 0; i < n; i++) {
    float d = fabsf(a[i] - b[i]);
    if (d > worst) worst = d;
  }
  return worst;
}

int main(int argc, char **argv) {
  int fp8_kv = 0;
  if (argc == 3 && !strcmp(argv[2], "--fp8-kv"))
    fp8_kv = 1;
  else if (argc != 2)
    die("usage: model-inkling2 CHECKPOINT [--fp8-kv]");
  check(eremite_init(&(eremite_process){.abi = EREMITE_ABI,
                                        .memory_gb = MEMORY_GB,
                                        .reserve_gb = RESERVE_GB}) == 0,
        "engine initializes");
  eremite_model *m =
      eremite_open(&(eremite_config){.abi = EREMITE_ABI,
                                     .model = argv[1],
                                     .ctx = CONTEXT,
                                     .deepseek = {.draft = MTP_DRAFTS},
                                     .inkling2 = {.fp8_kv = fp8_kv}});
  double t_load0 = now();
  int loaded = m && eremite_load(m) && eremite_is_loaded(m);
  double t_load = now() - t_load0;
  check(loaded, "Inkling-2-Mini loads");
  if (!loaded) return 1;
  uint8_t ident[STATE_IDENTITY_BYTES];
  eremite_state_identity(m, ident);
  printf("loaded Inkling-2-Mini in %.2f s (drafts_per_pass=%d, fp8_kv=%d, "
         "state_id=%02x%02x%02x%02x)\n",
         t_load, eremite_drafts_per_pass(m), fp8_kv, ident[0], ident[1],
         ident[2], ident[3]);
  check(eremite_drafts_per_pass(m) == MTP_DRAFTS,
        "MTP draft head loads with 7 drafts per pass");

  int vocab = eremite_vocab_size(m);
  eremite_tokenizer *tk = eremite_model_tokenizer(m);

  // 1. Golden first-step logits and 30-token greedy completion.
  int32_t prompt_ids[MAX_TOKENS];
  int n_prompt = eremite_tokenize(tk, GOLDEN_PROMPT, strlen(GOLDEN_PROMPT), 1,
                                  prompt_ids, MAX_TOKENS);
  check(n_prompt > 0, "golden prompt tokenizes");

  eremite_state *s = eremite_state_new(m);
  size_t ctx_bytes = eremite_state_bytes(m, s, CONTEXT);
  size_t snap_bytes = eremite_snapshot_bytes(m, 0);
  printf("state@%d: %.2f MiB, snapshot: %.2f MiB\n", CONTEXT,
         (double)ctx_bytes / (1024.0 * 1024.0),
         (double)snap_bytes / (1024.0 * 1024.0));
  if (fp8_kv) {
    check(ctx_bytes < 200u * 1024u * 1024u && snap_bytes < 120u * 1024u * 1024u,
          "fp8_kv halves KV cache and snapshot footprint");
  }
  const float *lg =
      eremite_prefill(m, s, prompt_ids, n_prompt, 0, 0, -1, NULL, NULL, NULL);
  float *first_logits = xmalloc((size_t)vocab * sizeof(float));
  memcpy(first_logits, lg, (size_t)vocab * sizeof(float));

  float worst_golden = 0.0f;
  printf("first logits[:5]:");
  for (int i = 0; i < GOLDEN_LOGIT_COUNT; i++) {
    printf(" %.4f (ref %.4f)", first_logits[i], GOLDEN_LOGITS[i]);
    float d = fabsf(first_logits[i] - GOLDEN_LOGITS[i]);
    if (d > worst_golden) worst_golden = d;
  }
  printf("\n");
  char msg[160];
  float golden_tol = fp8_kv ? 2.5f : GOLDEN_LOGIT_TOL;
  snprintf(msg, sizeof msg,
           "first-step logits[:5] match B200 golden (max diff %.4f < %.4f)",
           worst_golden, golden_tol);
  check(worst_golden < golden_tol, msg);

  int32_t gen[GOLDEN_STEPS];
  char decoded[2048] = "";
  size_t dec_len = 0;
  for (int step = 0; step < GOLDEN_STEPS; step++) {
    gen[step] = argmax(lg, vocab);
    size_t plen = 0;
    const char *piece = eremite_token_bytes(tk, gen[step], &plen);
    if (piece && plen > 0 && dec_len + plen < sizeof decoded) {
      memcpy(decoded + dec_len, piece, plen);
      dec_len += plen;
      decoded[dec_len] = '\0';
    }
    if (step + 1 < GOLDEN_STEPS) {
      int32_t pos = n_prompt + step;
      lg = eremite_decode_rows(m, &s, &gen[step], &pos, 1);
    }
  }
  printf("greedy %d tokens: %s\n", GOLDEN_STEPS, decoded);
  if (!fp8_kv) {
    check(!strcmp(decoded, GOLDEN_COMPLETION),
          "30-token greedy completion matches B200 golden verbatim");
  } else {
    check(contains_ci(decoded, "sky") && contains_ci(decoded, "blue"),
          "30-token FP8 KV greedy completion stays coherent on prompt");
  }

  // 2. Stepwise decode vs prefill agreement on the prompt.
  eremite_state *s_step = eremite_state_new(m);
  const float *step_lg = NULL;
  for (int i = 0; i < n_prompt; i++)
    step_lg = eremite_decode_rows(m, &s_step, &prompt_ids[i], &i, 1);
  float *step_copy = xmalloc((size_t)vocab * sizeof(float));
  memcpy(step_copy, step_lg, (size_t)vocab * sizeof(float));
  printf("step  logits[:5]:");
  for (int i = 0; i < GOLDEN_LOGIT_COUNT; i++) printf(" %.4f", step_copy[i]);
  printf(" (argmax %d vs prefill %d)\n", argmax(step_copy, vocab), gen[0]);
  float diff_step = max_abs_diff(first_logits, step_copy, vocab);
  float step_tol = fp8_kv ? 2.5f : EQUIV_TOL;
  snprintf(msg, sizeof msg,
           "stepwise decode matches prefill (max diff %.4f < %.4f)", diff_step,
           step_tol);
  check(diff_step < step_tol && argmax(step_copy, vocab) == gen[0], msg);

  // 3. Snapshot capture during prefill + state_copy + snapshot_restore.
  int cap_pos = n_prompt / 2;
  eremite_state *s_cap = eremite_state_new(m);
  eremite_snapshot *snap = NULL;
  const float *cap_full = eremite_prefill(m, s_cap, prompt_ids, n_prompt, 0, 0,
                                          cap_pos, &snap, NULL, NULL);
  float *cap_copy = xmalloc((size_t)vocab * sizeof(float));
  memcpy(cap_copy, cap_full, (size_t)vocab * sizeof(float));
  check(snap != NULL, "prefill captures snapshot at mid-prompt");
  float diff_cap = max_abs_diff(first_logits, cap_copy, vocab);
  printf("cap   logits[:5]:");
  for (int i = 0; i < GOLDEN_LOGIT_COUNT; i++) printf(" %.4f", cap_copy[i]);
  printf(" (diff vs full %.4f)\n", diff_cap);
  check(diff_cap < EQUIV_TOL && argmax(cap_copy, vocab) == gen[0],
        "prefill with capture matches full prefill");

  eremite_state *s_fork = eremite_state_new(m);
  eremite_state_copy(m, s_fork, s_cap, cap_pos);
  eremite_snapshot_restore(m, s_fork, snap);
  const float *fork_lg = eremite_prefill(m, s_fork, prompt_ids, n_prompt,
                                         cap_pos, 0, -1, NULL, NULL, NULL);
  float diff_fork_cap = max_abs_diff(cap_copy, fork_lg, vocab);
  printf("fork  logits[:5]:");
  for (int i = 0; i < GOLDEN_LOGIT_COUNT; i++) printf(" %.4f", fork_lg[i]);
  printf(" (diff vs cap %.6f)\n", diff_fork_cap);
  snprintf(
      msg, sizeof msg,
      "state_copy + snapshot_restore matches capture exactly (%.6f < %.6f)",
      diff_fork_cap, EXACT_TOL);
  check(diff_fork_cap < EXACT_TOL, msg);
  free(step_copy);
  free(cap_copy);

  // 3b. Sliding-window ring wrap-around during chunked prefill (pos > 1024):
  // prefill 1024 tokens, then compare a 512-token chunked prefill
  // (pos 1024..1535) against 64x8-token safe verify steps through pos 1535,
  // checking determinism, logit agreement, and 8-token greedy continuation.
  // Also verify a 64-token wrap chunk (pos 1024..1087, exceeding the 16-slot
  // rewind margin) against safe steps within EQUIV_TOL.
  {
    constexpr int LONG_PREFIX = 1024;
    constexpr int SHORT_WRAP = 64;
    constexpr int LONG_CHUNK = 512;
    constexpr int SAFE_STEP = 8;
    constexpr int WRAP_CONT_STEPS = 8;
    const char *wrap_text =
        "The sky looks blue because molecules in the atmosphere scatter "
        "shorter wavelengths of sunlight more strongly than longer red "
        "wavelengths. At sunset light travels through more air, leaving red "
        "and orange tones across the horizon. ";
    int32_t wrap_toks[256];
    int n_wrap =
        eremite_tokenize(tk, wrap_text, strlen(wrap_text), 0, wrap_toks,
                         (int)(sizeof wrap_toks / sizeof *wrap_toks));
    int32_t long_ids[LONG_PREFIX + LONG_CHUNK];
    for (int i = 0; i < LONG_PREFIX; i++)
      long_ids[i] = prompt_ids[i % n_prompt];
    for (int i = 0; i < LONG_CHUNK; i++)
      long_ids[LONG_PREFIX + i] = wrap_toks[i % n_wrap];

    eremite_state *s_long_a = eremite_state_new(m);
    eremite_state *s_long_b = eremite_state_new(m);
    eremite_prefill(m, s_long_a, long_ids, LONG_PREFIX, 0, 0, -1, NULL, NULL,
                    NULL);
    eremite_snapshot *snap_1024 =
        eremite_snapshot_take(m, s_long_a, LONG_PREFIX, NULL);
    eremite_state_copy(m, s_long_b, s_long_a, LONG_PREFIX);
    eremite_snapshot_restore(m, s_long_b, snap_1024);

    // 64-token wrap chunk (exceeds 16-slot rewind margin, short enough for
    // tight per-logit EQUIV_TOL check).
    eremite_state *s_short_a = eremite_state_new(m);
    eremite_state *s_short_b = eremite_state_new(m);
    eremite_state_copy(m, s_short_a, s_long_a, LONG_PREFIX);
    eremite_snapshot_restore(m, s_short_a, snap_1024);
    eremite_state_copy(m, s_short_b, s_long_a, LONG_PREFIX);
    eremite_snapshot_restore(m, s_short_b, snap_1024);
    const float *short_ref_last = NULL;
    for (int off = 0; off < SHORT_WRAP; off += SAFE_STEP) {
      const float *vl =
          eremite_verify(m, s_short_a, &long_ids[LONG_PREFIX + off], SAFE_STEP,
                         LONG_PREFIX + off);
      short_ref_last = vl + (size_t)(SAFE_STEP - 1) * vocab;
    }
    float *short_ref = xmalloc((size_t)vocab * sizeof(float));
    memcpy(short_ref, short_ref_last, (size_t)vocab * sizeof(float));
    const float *short_pref =
        eremite_prefill(m, s_short_b, long_ids, LONG_PREFIX + SHORT_WRAP,
                        LONG_PREFIX, 0, -1, NULL, NULL, NULL);
    float short_diff = max_abs_diff(short_ref, short_pref, vocab);
    int32_t short_arg_ref = argmax(short_ref, vocab);
    int32_t short_arg_pref = argmax(short_pref, vocab);
    float short_tol = fp8_kv ? 2.5f : EQUIV_TOL;
    snprintf(msg, sizeof msg,
             "64-tok wrap prefill matches safe steps (%.4f < %.4f)", short_diff,
             short_tol);
    check(short_diff < short_tol && short_arg_pref == short_arg_ref, msg);
    free(short_ref);
    eremite_state_free(m, s_short_a);
    eremite_state_free(m, s_short_b);

    // 64x8-token safe verify steps across 1024..1535, plus 8 greedy steps.
    const float *ref_last = NULL;
    for (int off = 0; off < LONG_CHUNK; off += SAFE_STEP) {
      const float *vl =
          eremite_verify(m, s_long_a, &long_ids[LONG_PREFIX + off], SAFE_STEP,
                         LONG_PREFIX + off);
      ref_last = vl + (size_t)(SAFE_STEP - 1) * vocab;
    }
    float *ref_copy = xmalloc((size_t)vocab * sizeof(float));
    memcpy(ref_copy, ref_last, (size_t)vocab * sizeof(float));
    int32_t ref_cont[WRAP_CONT_STEPS];
    ref_cont[0] = argmax(ref_copy, vocab);
    for (int step = 1; step < WRAP_CONT_STEPS; step++) {
      int32_t p = LONG_PREFIX + LONG_CHUNK + step - 1;
      const float *dl =
          eremite_decode_rows(m, &s_long_a, &ref_cont[step - 1], &p, 1);
      ref_cont[step] = argmax(dl, vocab);
    }

    // One 512-token chunked prefill across 1024..1535, plus a second identical
    // prefill to verify determinism, plus 8 greedy decode steps.
    eremite_state *s_long_c = eremite_state_new(m);
    eremite_state_copy(m, s_long_c, s_long_b, LONG_PREFIX);
    eremite_snapshot_restore(m, s_long_c, snap_1024);
    const float *pref_last_ptr =
        eremite_prefill(m, s_long_b, long_ids, LONG_PREFIX + LONG_CHUNK,
                        LONG_PREFIX, 0, -1, NULL, NULL, NULL);
    float *pref_copy = xmalloc((size_t)vocab * sizeof(float));
    memcpy(pref_copy, pref_last_ptr, (size_t)vocab * sizeof(float));
    const float *pref_c_ptr =
        eremite_prefill(m, s_long_c, long_ids, LONG_PREFIX + LONG_CHUNK,
                        LONG_PREFIX, 0, -1, NULL, NULL, NULL);
    float diff_det = max_abs_diff(pref_copy, pref_c_ptr, vocab);
    eremite_state_free(m, s_long_c);

    double sum_abs = 0.0;
    for (int i = 0; i < vocab; i++)
      sum_abs += fabsf(ref_copy[i] - pref_copy[i]);
    double mean_wrap = sum_abs / vocab;
    int32_t arg_ref = ref_cont[0];
    int32_t arg_pref = argmax(pref_copy, vocab);
    float top_diff = fabsf(pref_copy[arg_ref] - ref_copy[arg_ref]);
    int32_t pref_cont[WRAP_CONT_STEPS];
    pref_cont[0] = arg_pref;
    for (int step = 1; step < WRAP_CONT_STEPS; step++) {
      int32_t p = LONG_PREFIX + LONG_CHUNK + step - 1;
      const float *dl =
          eremite_decode_rows(m, &s_long_b, &pref_cont[step - 1], &p, 1);
      pref_cont[step] = argmax(dl, vocab);
    }
    int cont_match = !memcmp(ref_cont, pref_cont, sizeof ref_cont);
    printf("sliding wrap pos=1024..1535: det %.6f, mean %.4f, top diff %.4f "
           "(%.4f vs %.4f), 8-tok greedy match=%d\n",
           diff_det, mean_wrap, top_diff, pref_copy[arg_ref], ref_copy[arg_ref],
           cont_match);
    free(pref_copy);
    snprintf(msg, sizeof msg,
             "512-tok wrap prefill is deterministic (%.6f < %.6f)", diff_det,
             EXACT_TOL);
    check(diff_det < EXACT_TOL, msg);
    float mean_tol = fp8_kv ? 1.0f : 0.75f;
    snprintf(msg, sizeof msg,
             "512-tok wrap prefill matches safe steps (mean %.4f < %.4f, top "
             "%.4f < %.4f)",
             mean_wrap, mean_tol, top_diff, EQUIV_TOL);
    check(mean_wrap < mean_tol && top_diff < EQUIV_TOL && arg_pref == arg_ref,
          msg);
    check(cont_match,
          "8-token greedy continuation after 512-tok wrap matches safe steps");
    free(ref_copy);
    eremite_snapshot_free(m, snap_1024);
    eremite_state_free(m, s_long_a);
    eremite_state_free(m, s_long_b);
  }

  // 4. Batched multi-state decode (m = 2) vs single-state decode.
  eremite_state *pair[BATCH_M] = {s_step, s_fork};
  int32_t pair_tok[BATCH_M] = {gen[0], gen[0]};
  int32_t pair_pos[BATCH_M] = {n_prompt, n_prompt};
  const float *batched_lg =
      eremite_decode_rows(m, pair, pair_tok, pair_pos, BATCH_M);
  int32_t next0 = argmax(batched_lg, vocab);
  int32_t next1 = argmax(batched_lg + vocab, vocab);
  check(next0 == gen[1] && next1 == gen[1],
        "batched multi-state decode matches single-state argmax");

  // 5. Speculative verify + accept vs sequential decode, plus live MTP
  //    propose_drafts lossless equivalence and fork equivalence.
  eremite_state *s_ver = eremite_state_new(m);
  eremite_prefill(m, s_ver, prompt_ids, n_prompt, 0, 0, -1, NULL, NULL, NULL);
  int32_t vtoks[4] = {gen[0], gen[1], gen[2], gen[3]};
  const float *vlg = eremite_verify(m, s_ver, vtoks, 4, n_prompt);
  int ver_ok = 1;
  for (int i = 0; i < 4; i++)
    if (argmax(vlg + (size_t)i * vocab, vocab) != gen[i + 1]) ver_ok = 0;
  check(ver_ok, "verify produces matching argmax for 4 speculative tokens");
  eremite_accept(m, s_ver, vtoks, 2, n_prompt);
  int32_t p2 = n_prompt + 2;
  const float *after_acc = eremite_decode_rows(m, &s_ver, &gen[2], &p2, 1);
  check(argmax(after_acc, vocab) == gen[3],
        "accept + rewind continues with matching next token");

  // 5b. Check that snapshot + state_copy fork yields identical MTP proposals.
  eremite_sampler *greedy = eremite_sampler_new(0.0, 1.0, 0, 1, 0);
  int32_t drafts_cap[MTP_DRAFTS] = {0}, drafts_fork[MTP_DRAFTS] = {0};
  eremite_propose_drafts(m, s_cap, gen[0], n_prompt, drafts_cap, MTP_DRAFTS,
                         greedy);
  // Restore s_fork back to cap_pos and re-prefill to n_prompt, then draft.
  eremite_state *s_fork2 = eremite_state_new(m);
  eremite_state_copy(m, s_fork2, s_cap, cap_pos);
  eremite_snapshot_restore(m, s_fork2, snap);
  eremite_prefill(m, s_fork2, prompt_ids, n_prompt, cap_pos, 0, -1, NULL, NULL,
                  NULL);
  eremite_propose_drafts(m, s_fork2, gen[0], n_prompt, drafts_fork, MTP_DRAFTS,
                         greedy);
  check(!memcmp(drafts_cap, drafts_fork, sizeof drafts_cap),
        "MTP propose_drafts after snapshot fork matches original exactly");
  eremite_state_free(m, s_fork2);

  // 5c. End-to-end speculative decoding across the 30-token golden completion.
  eremite_state *s_spec = eremite_state_new(m);
  const float *slg = eremite_prefill(m, s_spec, prompt_ids, n_prompt, 0, 0, -1,
                                     NULL, NULL, NULL);
  int32_t spec_gen[GOLDEN_STEPS];
  int spec_n = 0, spec_passes = 0, spec_kept = 0;
  double t_prop = 0.0, t_ver = 0.0;
  int32_t cur_tok = argmax(slg, vocab);
  int32_t cur_pos = n_prompt;
  while (spec_n < GOLDEN_STEPS) {
    int room = GOLDEN_STEPS - spec_n - 1;
    int k = room < MTP_DRAFTS ? room : MTP_DRAFTS;
    if (k == 0) {
      spec_gen[spec_n++] = cur_tok;
      break;
    }
    int32_t rows[MTP_DRAFTS + 1] = {cur_tok};
    double tp0 = now();
    const double *q = eremite_propose_drafts(m, s_spec, cur_tok, cur_pos,
                                             rows + 1, k, greedy);
    t_prop += now() - tp0;
    double tv0 = now();
    const float *vl = eremite_verify(m, s_spec, rows, k + 1, cur_pos);
    t_ver += now() - tv0;
    int kept = 0;
    int32_t nxt =
        eremite_sample_verify_drafts(m, vl, rows + 1, k, q, greedy, &kept);
    eremite_accept(m, s_spec, rows, kept + 1, cur_pos);
    for (int i = 0; i <= kept && spec_n < GOLDEN_STEPS; i++)
      spec_gen[spec_n++] = rows[i];
    cur_pos += kept + 1;
    cur_tok = nxt;
    spec_passes++;
    spec_kept += kept;
  }
  double mean_kept = spec_passes ? (double)spec_kept / spec_passes : 0.0;
  printf("MTP golden: %d passes, %.2f of %d drafts kept/pass "
         "(propose %.1f ms, verify %.1f ms)\n",
         spec_passes, mean_kept, MTP_DRAFTS, 1000.0 * t_prop / spec_passes,
         1000.0 * t_ver / spec_passes);
  check(!memcmp(spec_gen, gen, sizeof gen),
        "MTP speculative decoding matches 30-token B200 golden verbatim");
  check(mean_kept >= MIN_MTP_KEPT_PER_PASS,
        "MTP draft head achieves healthy draft acceptance rate");
  eremite_state_free(m, s_spec);

  // 6. Live multimodal vision check on a synthetic 160x160 solid red PNG.
  uint8_t *red_rgb = xmalloc((size_t)IMAGE_SIDE * IMAGE_SIDE * 3);
  for (int i = 0; i < IMAGE_SIDE * IMAGE_SIDE; i++) {
    red_rgb[i * 3 + 0] = 255;
    red_rgb[i * 3 + 1] = 0;
    red_rgb[i * 3 + 2] = 0;
  }
  size_t png_len = 0;
  const char *ierr = NULL;
  uint8_t *png =
      image_encode_png(red_rgb, IMAGE_SIDE, IMAGE_SIDE, &png_len, &ierr);
  free(red_rgb);
  check(png != NULL, "synthetic red PNG encodes");
  const uint8_t *png_arr[1] = {png};
  size_t len_arr[1] = {png_len};
  char merr[128] = "";
  eremite_media *med =
      eremite_media_open(m, png_arr, len_arr, 1, merr, sizeof merr);
  check(med != NULL, "eremite_media_open accepts PNG for Inkling-2-Mini");
  int32_t img_raw[MAX_TOKENS], img_exp[MAX_TOKENS];
  int n_iraw = eremite_tokenize(tk, IMAGE_PROMPT, strlen(IMAGE_PROMPT), 1,
                                img_raw, MAX_TOKENS);
  int n_iexp = eremite_media_expand(med, img_raw, n_iraw, img_exp, MAX_TOKENS);
  check(n_iexp == n_iraw + 15,
        "160x160 image expands 1 placeholder into 16 (4x4) image tokens");
  double tv0 = now();
  int encoded = eremite_media_encode(med, 0);
  double tv = now() - tv0;
  check(encoded == 1, "eremite_media_encode runs 23-layer ViT + projector");
  eremite_state *s_vis = eremite_state_new(m);
  const float *v_lg =
      eremite_prefill(m, s_vis, img_exp, n_iexp, 0, 0, -1, NULL, NULL, med);
  char vtext[1024] = "";
  size_t vlen = 0;
  for (int step = 0; step < IMAGE_GEN_STEPS; step++) {
    int32_t id = argmax(v_lg, vocab);
    if (eremite_is_stop_token(m, id)) break;
    size_t plen = 0;
    const char *piece = eremite_token_bytes(tk, id, &plen);
    if (piece && plen > 0 && vlen + plen < sizeof vtext) {
      memcpy(vtext + vlen, piece, plen);
      vlen += plen;
      vtext[vlen] = '\0';
    }
    int32_t pos = n_iexp + step;
    v_lg = eremite_decode_rows(m, &s_vis, &id, &pos, 1);
  }
  printf("vision encode %.3f s, reply: %s\n", tv, vtext);
  check(contains_ci(vtext, "red"),
        "multimodal vision reply identifies solid red image");
  eremite_state_free(m, s_vis);
  eremite_media_close(med);
  free(png);

  // 7. Measure 512-token prefill and 32-token single-stream decode speed.
  int32_t bench_ids[BENCH_PROMPT_TOKENS];
  for (int i = 0; i < BENCH_PROMPT_TOKENS; i++)
    bench_ids[i] = prompt_ids[i % n_prompt];
  eremite_state *s_bench = eremite_state_new(m);
  double t0 = now();
  const float *blg = eremite_prefill(m, s_bench, bench_ids, BENCH_PROMPT_TOKENS,
                                     0, 0, -1, NULL, NULL, NULL);
  double t_prefill = now() - t0;
  int32_t tok = argmax(blg, vocab);
  double td0 = now();
  for (int step = 0; step < BENCH_DECODE_STEPS; step++) {
    int32_t pos = BENCH_PROMPT_TOKENS + step;
    blg = eremite_decode_rows(m, &s_bench, &tok, &pos, 1);
    tok = argmax(blg, vocab);
  }
  double t_decode = now() - td0;
  printf("measured speed: prefill %d tok in %.3f s (%.1f tok/s), "
         "decode %d tok in %.3f s (%.1f tok/s)\n",
         BENCH_PROMPT_TOKENS, t_prefill, BENCH_PROMPT_TOKENS / t_prefill,
         BENCH_DECODE_STEPS, t_decode, BENCH_DECODE_STEPS / t_decode);

  // 7b. Measure MTP speculative decoding with DraftChoice on code generation.
  {
    const char *code_prompt =
        "<|message_system|><|content_text|>Thinking effort level: 0"
        "<|end_message|><|message_user|><|content_text|>"
        "Write a complete Python implementation of merge sort with docstrings "
        "and example usage.<|end_message|>";
    int32_t cids[MAX_TOKENS];
    int nc = eremite_tokenize(tk, code_prompt, strlen(code_prompt), 1, cids,
                              MAX_TOKENS);
    eremite_state *sc = eremite_state_new(m);
    const float *clg =
        eremite_prefill(m, sc, cids, nc, 0, 0, -1, NULL, NULL, NULL);
    eremite_draft_choice *choice = eremite_draft_choice_new();
    int32_t ctok = argmax(clg, vocab), cpos = nc;
    int cgen = 0, cpasses = 0, ckept = 0;
    double tc0 = now();
    while (cgen < BENCH_MTP_STEPS) {
      int room = BENCH_MTP_STEPS - cgen - 1;
      int most = room < MTP_DRAFTS ? room : MTP_DRAFTS;
      int k = most > 0 ? eremite_draft_choice_next_count(choice, most) : 0;
      double p0 = now();
      int kept = 0;
      int32_t nxt = 0;
      if (k > 0) {
        int32_t rows[MTP_DRAFTS + 1] = {ctok};
        const double *q =
            eremite_propose_drafts(m, sc, ctok, cpos, rows + 1, k, greedy);
        const float *vl = eremite_verify(m, sc, rows, k + 1, cpos);
        nxt =
            eremite_sample_verify_drafts(m, vl, rows + 1, k, q, greedy, &kept);
        eremite_accept(m, sc, rows, kept + 1, cpos);
        cpasses++;
        ckept += kept;
      } else {
        const float *dl = eremite_decode_rows(m, &sc, &ctok, &cpos, 1);
        nxt = argmax(dl, vocab);
      }
      if (most > 0)
        eremite_draft_choice_record_pass(choice, k, kept, now() - p0);
      cgen += kept + 1;
      cpos += kept + 1;
      ctok = nxt;
    }
    double tc = now() - tc0;
    double mtp_tps = cgen / tc;
    printf("measured MTP (DraftChoice): %d tok in %.3f s (%.1f tok/s, %.2f "
           "kept/pass over %d spec passes)\n",
           cgen, tc, mtp_tps, cpasses ? (double)ckept / cpasses : 0.0, cpasses);
    check(mtp_tps > BENCH_DECODE_STEPS / t_decode,
          "MTP speculative decoding beats plain decode speed");
    eremite_draft_choice_free(choice);
    eremite_state_free(m, sc);
  }
  eremite_sampler_free(greedy);

  free(first_logits);
  eremite_snapshot_free(m, snap);
  eremite_state_free(m, s);
  eremite_state_free(m, s_step);
  eremite_state_free(m, s_cap);
  eremite_state_free(m, s_fork);
  eremite_state_free(m, s_ver);
  eremite_state_free(m, s_bench);
  return failures != 0;
}
