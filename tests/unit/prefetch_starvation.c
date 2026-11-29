#include "check.h"
#include "deferred_reads.h"
#include "residency_stand_ins.h"
#include "engine/expert_store.c"
#include "store_layout.h"
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

// Tests that a prompt pass's bulk read-ahead queue neither starves a concurrent
// decoding pass's read-ahead admissions nor delays its queued pieces behind
// prompt pieces. Reads come from /dev/zero; no reader thread or GPU buffer is
// made.

int main(void) {
  st = store_create();

  enum {
    // Bulk prompt read-aheads queued ahead of the decoding pass.
    PROMPT_COUNT = 16,
    // Decoding pass read-ahead admission base per pass.
    DECODE_LIMIT = 4,
    // Decoding passes competing with the prompt pass (other_passes = 1).
    OTHER_PASSES = 1,
    // Total decoding read-aheads admitted with one other pass active.
    DECODE_MAX = DECODE_LIMIT * (1 + OTHER_PASSES),
    // Total fixture slots: prompt experts plus decoding experts plus one extra.
    SLOTS = PROMPT_COUNT + DECODE_MAX + 1,
    // Prompt pass layer and its next layer being read ahead.
    PROMPT_LAYER = 2,
    PROMPT_NEXT = 3,
    // Higher layer read ahead by the concurrent decoding pass.
    DECODE_LAYER = 20,
    // Fixed span length per fixture expert.
    SPAN_BYTES = 16384,
    // Slot buffer size for each fixture expert.
    SLOT_BYTES = 65536
  };

  Slot fixture[SLOTS] = {0};
  double priorities[SLOTS];
  int prompt_ids[PROMPT_COUNT];
  int decode_ids[DECODE_MAX + 1];
  int fd = open("/dev/zero", O_RDONLY);
  if (fd < 0) return 1;

  st->slots = fixture, st->score = priorities;
  st->max_slots = st->cap = st->nslots = SLOTS;
  st->nfree = st->npinned = 0;
  st->head = SLOTS - 1, st->tail = 0, st->token = 10, st->weight = 1;
  st->serving = -1;
  st->other_passes = OTHER_PASSES;
  memset(st->where, 0xff, WHERE_BYTES);

  expert_spans[PROMPT_NEXT] = 1;
  expert_spans[DECODE_LAYER] = 1;
  for (int i = 0; i < SLOTS; i++) {
    fixture[i].b.ptr = calloc(1, SLOT_BYTES);
    fixture[i].b.size = SLOT_BYTES;
    if (!fixture[i].b.ptr) die("fixture allocation failed");
    fixture[i].mapped = 1;
    fixture[i].layer = 0;
    fixture[i].expert = -1;
    fixture[i].prev = i == SLOTS - 1 ? -1 : i + 1;
    fixture[i].next = i ? i - 1 : -1;
    priorities[i] = -INFINITY;
  }
  for (int k = 0; k < PROMPT_COUNT; k++) {
    prompt_ids[k] = k;
    expert_span[PROMPT_NEXT][k][0] = (FileSpan){fd, 0, SPAN_BYTES};
  }
  for (int k = 0; k < DECODE_MAX + 1; k++) {
    decode_ids[k] = k;
    expert_span[DECODE_LAYER][k][0] = (FileSpan){fd, 0, SPAN_BYTES};
  }

  // Prompt pass queues bulk read-aheads for layer 3.
  st->pass_layer = PROMPT_LAYER;
  expert_store_read_ahead(st, PROMPT_NEXT, prompt_ids, PROMPT_COUNT,
                          PROMPT_COUNT);
  check(atomic_load(&st->prefetching) == PROMPT_COUNT,
        "the prompt pass queues its bulk read-aheads");

  // Concurrent decoding pass reads ahead for layer 20.
  st->pass_layer = -1;
  expert_store_read_ahead(st, DECODE_LAYER, decode_ids, DECODE_LIMIT,
                          DECODE_LIMIT);
  int admitted = 0;
  for (int k = 0; k < DECODE_LIMIT; k++)
    admitted += WHERE(DECODE_LAYER, decode_ids[k]) >= 0;
  check(admitted == DECODE_LIMIT,
        "decoding read-aheads are admitted beside a full prompt queue");

  // Decoding pieces must sit ahead of prompt pieces in the reader queue even
  // though DECODE_LAYER > PROMPT_NEXT.
  uint32_t queued = st->qtail - st->qhead;
  check(queued == (uint32_t)(PROMPT_COUNT + DECODE_LIMIT),
        "all prompt and decoding read-ahead pieces are queued");
  int decode_first = queued >= DECODE_LIMIT;
  for (uint32_t k = 0; k < DECODE_LIMIT && k < queued; k++) {
    uint32_t q = st->queue[(st->qhead + k) % QUEUE];
    if (fixture[q >> 4].layer != DECODE_LAYER) decode_first = 0;
  }
  check(decode_first,
        "decoding read-aheads sit ahead of prompt read-aheads in the queue");

  // Decoding still respects its own per-pass admission ceiling.
  expert_store_read_ahead(st, DECODE_LAYER, decode_ids + DECODE_LIMIT,
                          DECODE_MAX - DECODE_LIMIT + 1, DECODE_LIMIT);
  int total_decode = 0;
  for (int k = 0; k < DECODE_MAX + 1; k++)
    total_decode += WHERE(DECODE_LAYER, decode_ids[k]) >= 0;
  check(total_decode == DECODE_MAX,
        "decoding read-aheads stop at their own admission limit");

  // reads_notify must not fire immediately on an already-finished expert while
  // another expert in the same wait is still reading.
  int pair[2] = {decode_ids[0], decode_ids[1]};
  int s0 = WHERE(DECODE_LAYER, pair[0]), s1 = WHERE(DECODE_LAYER, pair[1]);
  atomic_store(&fixture[s0].taken[0], 1);
  piece_finished(st, &fixture[s0], 1);
  ThreadsEvent *ev = threads_event_new();
  ReadsWait rw = {st, DECODE_LAYER, pair, 2};
  reads_notify(&rw, ev);
  check(!reads_ready(&rw) && !threads_event_take(ev),
        "reads_notify waits on a still-reading expert instead of a done one");
  atomic_store(&fixture[s1].taken[0], 1);
  piece_finished(st, &fixture[s1], 1);
  threads_event_wait(ev);
  check(reads_ready(&rw),
        "reads_notify signals the event once the pending expert finishes");
  threads_event_free(ev);

  deferred_run();
  for (int i = 0; i < SLOTS; i++) {
    cancel(st, i);
    free(fixture[i].b.ptr);
  }
  check(atomic_load(&st->prefetching) == 0 &&
            atomic_load(&st->decode_prefetching) == 0 &&
            atomic_load(&st->demand) == 0,
        "cancelling releases every read-ahead admission");
  close(fd);
  st->slots = NULL, st->score = NULL;
  return failures != 0;
}
