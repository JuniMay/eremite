#include "platform/memory_policy.h"
#include "base/error.h"
#include <pthread.h>
#include <stdlib.h>
#include <sys/mman.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

// macOS unified-memory policy backend:
// - Tracks the kept OS file-cache floor: lowers it whenever file cache drains,
//   and raises it when a measured guard-pool chunk or compression squeeze
//   shows the OS will not reclaim current file-backed pages. Any file cache
//   above the floor counts as available memory.
// - Optionally holds released and idle headroom above reserve in anonymous
//   mmap chunks filled with incompressible pseudo-random bytes so macOS's VM
//   compressor cannot collapse them back into file cache, while staying out of
//   Metal residency sets so GPU working-set budgets stay untouched.
// - Probes each growth chunk against live OS counters so growth stops and
//   reverts immediately if the chunk squeezes active memory or the compressor,
//   and attaches an async GCD memory-pressure listener that releases chunks
//   without waiting for the engine thread.

// Initial array capacity for guard-pool chunk pointers.
static constexpr size_t INITIAL_CHUNK_CAP = 32;
// Fixed stack batch size for lock-free munmap shedding without heap allocation.
static constexpr size_t SHED_BATCH_SIZE = 64;
// SplitMix64 / XorShift64* constants used to generate incompressible filler.
static constexpr uint64_t PRNG_SEED_INIT = 0x9E3779B97F4A7C15ull;
static constexpr uint64_t PRNG_STEP_MULT = 0x2545F4914F6CDD1Dull;
static constexpr unsigned PRNG_SHIFT_A = 12;
static constexpr unsigned PRNG_SHIFT_B = 25;
static constexpr unsigned PRNG_SHIFT_C = 27;
// Process-local compression growth (1 MiB) during a single guard chunk treated
// as direct squeeze on this process.
static constexpr uint64_t PROBE_OWN_COMP_LIMIT = 1ull << 20;
// System VM compressor growth (16 MiB) during a single 64 MiB guard chunk
// treated as macOS compressing active RAM instead of reclaiming file cache.
static constexpr uint64_t PROBE_SYS_COMP_LIMIT = 16ull << 20;
// Fraction denominator (1/4 = 25% of physical RAM) of system VM compressor
// occupancy above which guard-pool growth refuses to add more chunks.
static constexpr uint64_t MAX_COMPRESSOR_SHARE_DENOM = 4;
// Multiple of chunk size below which free physical pages are considered low
// enough after a probe chunk to require observable free or file-cache reclaim.
static constexpr uint64_t PROBE_LOW_FREE_CHUNKS = 2;
// Divisor of chunk size for the minimum free + file-cache drop expected when
// faulting a chunk into low free memory instead of compressing active RAM.
static constexpr uint64_t PROBE_MIN_RECLAIM_DIV = 2;

// Raw system readings collected outside the policy lock.
typedef struct {
  // Kernel page and compressor counters.
  SystemMemoryCounters counters;
  // Current OS memory pressure level.
  SystemMemoryPressure pressure;
  // Bytes of this process currently stored in the OS VM compressor.
  uint64_t own_compressed;
} MacosSample;

// Private context for the macOS unified-memory policy backend.
typedef struct {
  // Configuration parameters and injectable test hooks.
  PlatformMemoryMacosConfig cfg;
  // Protects file_cache_floor, chunks, nchunks, cap_chunks, prng, and shed_gen.
  // Never held across mmap/PRNG faulting or munmap calls.
  pthread_mutex_t lock;
  // Current kept file-cache floor (UINT64_MAX before first reading).
  uint64_t file_cache_floor;
  // Array of active guard-pool chunk pointers.
  void **chunks;
  // Count and capacity of `chunks`.
  size_t nchunks, cap_chunks;
  // Running PRNG state for generating distinct incompressible pages.
  uint64_t prng;
  // Monotonic generation incremented whenever chunks are shed so an in-flight
  // lock-free chunk allocation discards itself if an async pressure shed ran.
  uint64_t shed_gen;
#ifdef __APPLE__
  // Dedicated high-priority queue and source for async OS pressure shedding.
  dispatch_queue_t pressure_queue;
  // Dispatch source listening for macOS WARN and CRITICAL memory pressure.
  dispatch_source_t pressure_source;
  // Signaled when pressure_source finishes cancellation during teardown.
  dispatch_semaphore_t pressure_cancel_sem;
#endif
} MacosPolicy;

// Reads OS counters, pressure, and process-local compressed bytes without
// holding `p->lock`.
static MacosSample macos_sample(const MacosPolicy *p) {
  SystemMemoryCounters c = p->cfg.read_counters ? p->cfg.read_counters()
                                                : system_memory_read_counters();
  SystemMemoryPressure pressure =
      p->cfg.read_pressure ? p->cfg.read_pressure() : system_memory_pressure();
  uint64_t compressed = p->cfg.read_compressed ? p->cfg.read_compressed(0)
                                               : system_memory_compressed(0);
  return (MacosSample){
      .counters = c, .pressure = pressure, .own_compressed = compressed};
}

// Allocates one anonymous page-aligned chunk and faults every page with
// incompressible pseudo-random bytes so the macOS VM compressor cannot collapse
// it to near-zero bytes. Runs without holding `p->lock`.
static void *macos_alloc_chunk(const MacosPolicy *p, size_t bytes,
                               uint64_t *seed) {
  if (p->cfg.alloc_chunk) return p->cfg.alloc_chunk(bytes);
  void *mem =
      mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (mem == MAP_FAILED) return NULL;
  uint64_t prng = *seed;
  uint64_t s0 = prng ^ 0xA0761D6478BD642Full;
  uint64_t s1 = (prng * PRNG_STEP_MULT) ^ 0xE7037ED1A0B428DBull;
  uint64_t s2 = (s1 * PRNG_STEP_MULT) ^ 0x8EBC6AF09C88C6E3ull;
  uint64_t s3 = (s2 * PRNG_STEP_MULT) ^ 0x589965CC75374CC3ull;
  uint64_t *w = (uint64_t *)mem;
  size_t words = bytes / sizeof(uint64_t);
  size_t i = 0;
  for (; i + 4 <= words; i += 4) {
    s0 ^= s0 >> PRNG_SHIFT_A;
    s0 ^= s0 << PRNG_SHIFT_B;
    s0 ^= s0 >> PRNG_SHIFT_C;
    s1 ^= s1 >> PRNG_SHIFT_A;
    s1 ^= s1 << PRNG_SHIFT_B;
    s1 ^= s1 >> PRNG_SHIFT_C;
    s2 ^= s2 >> PRNG_SHIFT_A;
    s2 ^= s2 << PRNG_SHIFT_B;
    s2 ^= s2 >> PRNG_SHIFT_C;
    s3 ^= s3 >> PRNG_SHIFT_A;
    s3 ^= s3 << PRNG_SHIFT_B;
    s3 ^= s3 >> PRNG_SHIFT_C;
    w[i] = s0 * PRNG_STEP_MULT;
    w[i + 1] = s1 * PRNG_STEP_MULT;
    w[i + 2] = s2 * PRNG_STEP_MULT;
    w[i + 3] = s3 * PRNG_STEP_MULT;
  }
  for (; i < words; i++) {
    s0 ^= s0 >> PRNG_SHIFT_A;
    s0 ^= s0 << PRNG_SHIFT_B;
    s0 ^= s0 >> PRNG_SHIFT_C;
    w[i] = s0 * PRNG_STEP_MULT;
  }
  prng = s0 ^ s1 ^ s2 ^ s3;
  *seed = prng ? prng : PRNG_SEED_INIT;
  return mem;
}

// Frees one guard-pool chunk without holding `p->lock`.
static void macos_free_chunk(const MacosPolicy *p, void *ptr, size_t bytes) {
  if (!ptr) return;
  if (p->cfg.free_chunk) {
    p->cfg.free_chunk(ptr, bytes);
    return;
  }
  munmap(ptr, bytes);
}

// Releases `drop` chunks from `p` without allocating heap memory or holding
// `p->lock` across munmap calls. Returns total bytes released.
static uint64_t macos_drop_chunks(MacosPolicy *p, size_t drop) {
  size_t chunk = p->cfg.chunk_bytes;
  uint64_t freed = 0;
  while (drop > 0) {
    void *batch[SHED_BATCH_SIZE];
    size_t count = 0;
    pthread_mutex_lock(&p->lock);
    size_t take = drop < SHED_BATCH_SIZE ? drop : SHED_BATCH_SIZE;
    if (take > p->nchunks) take = p->nchunks;
    for (size_t i = 0; i < take; i++) batch[count++] = p->chunks[--p->nchunks];
    if (count > 0) p->shed_gen++;
    pthread_mutex_unlock(&p->lock);
    if (!count) break;
    for (size_t i = 0; i < count; i++) {
      macos_free_chunk(p, batch[i], chunk);
      freed += chunk;
    }
    drop -= count;
  }
  return freed;
}

// Returns bytes currently held in `p`'s guard pool.
static uint64_t macos_occupied_bytes(void *context) {
  MacosPolicy *p = context;
  pthread_mutex_lock(&p->lock);
  uint64_t bytes = (uint64_t)p->nchunks * (uint64_t)p->cfg.chunk_bytes;
  pthread_mutex_unlock(&p->lock);
  return bytes;
}

// Raises `p`'s kept file-cache floor to at least `bytes`.
static void macos_raise_file_cache_floor(void *context, uint64_t bytes) {
  MacosPolicy *p = context;
  pthread_mutex_lock(&p->lock);
  if (p->file_cache_floor == UINT64_MAX || bytes > p->file_cache_floor)
    p->file_cache_floor = bytes;
  pthread_mutex_unlock(&p->lock);
}

// Reads counters, lowers the file-cache floor when file cache has drained, and
// returns the unified-memory availability state.
static PlatformMemoryState macos_read(void *context) {
  MacosPolicy *p = context;
  MacosSample s = macos_sample(p);
  pthread_mutex_lock(&p->lock);
  if (s.counters.file < p->file_cache_floor)
    p->file_cache_floor = s.counters.file;
  uint64_t kept = p->file_cache_floor == UINT64_MAX ? 0 : p->file_cache_floor;
  uint64_t occupied = (uint64_t)p->nchunks * (uint64_t)p->cfg.chunk_bytes;
  pthread_mutex_unlock(&p->lock);
  uint64_t reclaimable_file =
      s.counters.file > kept ? s.counters.file - kept : 0;
  return (PlatformMemoryState){.total = s.counters.total,
                               .free = s.counters.free,
                               .file_cache = s.counters.file,
                               .file_cache_kept = kept,
                               .available = s.counters.free + reclaimable_file,
                               .occupied = occupied,
                               .compressor = s.counters.compressor,
                               .process_compressed = s.own_compressed,
                               .swapouts = s.counters.swapouts,
                               .compressions = s.counters.compressions,
                               .pressure = s.pressure};
}

// Synchronously releases at least `bytes` from the guard pool.
static uint64_t macos_release_occupied(void *context, uint64_t bytes) {
  MacosPolicy *p = context;
  if (!bytes) return 0;
  size_t chunk = p->cfg.chunk_bytes;
  size_t drop = (size_t)((bytes + chunk - 1) / chunk);
  return macos_drop_chunks(p, drop);
}

// Returns whether adding one guard chunk between `before` and `after` squeezed
// active memory or the compressor instead of taking free or reclaimable file
// pages.
static int probe_chunk_squeezed(const MacosSample *before,
                                const MacosSample *after, size_t chunk) {
  if (after->pressure >= SYSTEM_MEMORY_WARNING) return 1;
  if (after->own_compressed > before->own_compressed &&
      after->own_compressed - before->own_compressed >= PROBE_OWN_COMP_LIMIT)
    return 1;
  if (after->counters.compressor > before->counters.compressor &&
      after->counters.compressor - before->counters.compressor >=
          PROBE_SYS_COMP_LIMIT)
    return 1;
  if (after->counters.swapouts > before->counters.swapouts) return 1;
  uint64_t free_dropped = before->counters.free > after->counters.free
                              ? before->counters.free - after->counters.free
                              : 0;
  uint64_t file_dropped = before->counters.file > after->counters.file
                              ? before->counters.file - after->counters.file
                              : 0;
  uint64_t reclaimed = UINT64_MAX - free_dropped < file_dropped
                           ? UINT64_MAX
                           : free_dropped + file_dropped;
  if (after->counters.free < PROBE_LOW_FREE_CHUNKS * (uint64_t)chunk &&
      reclaimed < chunk / PROBE_MIN_RECLAIM_DIV)
    return 1;
  return 0;
}

// Grows or shrinks the guard pool toward `target_bytes`, growing by at most
// `max_grow_bytes` (0: unbounded). Measures each new chunk against live OS
// counters and immediately reverts and raises the file-cache floor on squeeze.
static uint64_t macos_set_occupied(void *context, uint64_t target_bytes,
                                   uint64_t max_grow_bytes) {
  MacosPolicy *p = context;
  if (!p->cfg.enable_occupy) target_bytes = 0;
  if (p->cfg.max_occupy_bytes && target_bytes > p->cfg.max_occupy_bytes)
    target_bytes = p->cfg.max_occupy_bytes;
  size_t chunk = p->cfg.chunk_bytes;
  size_t target_chunks = (size_t)(target_bytes / chunk);

  pthread_mutex_lock(&p->lock);
  size_t cur_chunks = p->nchunks;
  pthread_mutex_unlock(&p->lock);

  if (target_chunks < cur_chunks) {
    macos_drop_chunks(p, cur_chunks - target_chunks);
    return macos_occupied_bytes(p);
  }

  size_t add = target_chunks - cur_chunks;
  if (max_grow_bytes > 0) {
    size_t max_add = (size_t)(max_grow_bytes / chunk);
    if (max_add == 0 && target_chunks > cur_chunks) max_add = 1;
    if (add > max_add) add = max_add;
  }

  for (size_t i = 0; i < add; i++) {
    MacosSample before = macos_sample(p);
    if (before.pressure >= SYSTEM_MEMORY_WARNING) break;
    if (before.counters.total > 0 &&
        before.counters.compressor >=
            before.counters.total / MAX_COMPRESSOR_SHARE_DENOM)
      break;
    if (before.counters.free < chunk) break;

    pthread_mutex_lock(&p->lock);
    if (p->nchunks >= target_chunks) {
      pthread_mutex_unlock(&p->lock);
      break;
    }
    uint64_t seed = p->prng;
    uint64_t gen = p->shed_gen;
    pthread_mutex_unlock(&p->lock);

    void *mem = macos_alloc_chunk(p, chunk, &seed);
    if (!mem) break;

    MacosSample after = macos_sample(p);
    if (probe_chunk_squeezed(&before, &after, chunk)) {
      macos_free_chunk(p, mem, chunk);
      macos_raise_file_cache_floor(p, after.counters.file);
      break;
    }

    pthread_mutex_lock(&p->lock);
    if (p->shed_gen != gen) {
      pthread_mutex_unlock(&p->lock);
      macos_free_chunk(p, mem, chunk);
      break;
    }
    if (p->nchunks == p->cap_chunks) {
      size_t next_cap = p->cap_chunks ? p->cap_chunks * 2 : INITIAL_CHUNK_CAP;
      void **next = realloc(p->chunks, next_cap * sizeof *next);
      if (!next) {
        pthread_mutex_unlock(&p->lock);
        macos_free_chunk(p, mem, chunk);
        break;
      }
      p->chunks = next;
      p->cap_chunks = next_cap;
    }
    p->chunks[p->nchunks++] = mem;
    p->prng = seed;
    pthread_mutex_unlock(&p->lock);
  }
  return macos_occupied_bytes(p);
}

#ifdef __APPLE__
// Handles asynchronous macOS WARN and CRITICAL memory-pressure events by
// advancing shed_gen (aborting any in-flight chunk allocation) and immediately
// releasing every guard chunk without waiting for the engine thread.
static void macos_pressure_event(void *context) {
  MacosPolicy *p = context;
  pthread_mutex_lock(&p->lock);
  p->shed_gen++;
  pthread_mutex_unlock(&p->lock);
  macos_drop_chunks(p, SIZE_MAX);
}

// Signals teardown completion once the memory-pressure dispatch source stops.
static void macos_pressure_canceled(void *context) {
  MacosPolicy *p = context;
  dispatch_semaphore_signal(p->pressure_cancel_sem);
}
#endif

// Destroys the macOS backend context and releases all held guard chunks.
static void macos_destroy(void *context) {
  MacosPolicy *p = context;
  if (!p) return;
#ifdef __APPLE__
  if (p->pressure_source) {
    dispatch_source_cancel(p->pressure_source);
    dispatch_semaphore_wait(p->pressure_cancel_sem, DISPATCH_TIME_FOREVER);
    dispatch_release(p->pressure_source);
    dispatch_release(p->pressure_queue);
    dispatch_release(p->pressure_cancel_sem);
  }
#endif
  macos_drop_chunks(p, SIZE_MAX);
  pthread_mutex_destroy(&p->lock);
  free(p->chunks);
  free(p);
}

// Operations table for the macOS unified-memory policy backend.
static const PlatformMemoryOps MACOS_OPS = {
    .read = macos_read,
    .set_occupied = macos_set_occupied,
    .release_occupied = macos_release_occupied,
    .occupied_bytes = macos_occupied_bytes,
    .raise_file_cache_floor = macos_raise_file_cache_floor,
    .destroy = macos_destroy};

PlatformMemory *
platform_memory_new_macos(const PlatformMemoryMacosConfig *config) {
  MacosPolicy *p = calloc(1, sizeof *p);
  if (!p) die("out of memory for macOS memory policy");
  if (config) p->cfg = *config;
  if (!p->cfg.chunk_bytes)
    p->cfg.chunk_bytes = PLATFORM_MEMORY_DEFAULT_CHUNK_BYTES;
  if (!p->cfg.hysteresis_bytes)
    p->cfg.hysteresis_bytes = PLATFORM_MEMORY_DEFAULT_HYSTERESIS_BYTES;
  pthread_mutex_init(&p->lock, NULL);
  p->file_cache_floor = UINT64_MAX;
  p->prng = PRNG_SEED_INIT;

#ifdef __APPLE__
  if (p->cfg.enable_occupy && !p->cfg.alloc_chunk && !p->cfg.read_pressure) {
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    p->pressure_queue = dispatch_queue_create("eremite.memory_pressure", attr);
    p->pressure_cancel_sem = dispatch_semaphore_create(0);
    if (p->pressure_queue && p->pressure_cancel_sem) {
      p->pressure_source = dispatch_source_create(
          DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
          DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
          p->pressure_queue);
    }
    if (p->pressure_source) {
      dispatch_set_context(p->pressure_source, p);
      dispatch_source_set_event_handler_f(p->pressure_source,
                                          macos_pressure_event);
      dispatch_source_set_cancel_handler_f(p->pressure_source,
                                           macos_pressure_canceled);
      dispatch_resume(p->pressure_source);
    } else {
      if (p->pressure_queue) {
        dispatch_release(p->pressure_queue);
        p->pressure_queue = NULL;
      }
      if (p->pressure_cancel_sem) {
        dispatch_release(p->pressure_cancel_sem);
        p->pressure_cancel_sem = NULL;
      }
    }
  }
#endif

  PlatformMemory *pm = calloc(1, sizeof *pm);
  if (!pm) {
    macos_destroy(p);
    die("out of memory for platform memory handle");
  }
  pm->ops = &MACOS_OPS;
  pm->context = p;
  return pm;
}

void platform_memory_free(PlatformMemory *pm) {
  if (!pm) return;
  if (pm->ops && pm->ops->destroy) pm->ops->destroy(pm->context);
  free(pm);
}

PlatformMemoryState platform_memory_read(PlatformMemory *pm) {
  if (!pm || !pm->ops || !pm->ops->read) return (PlatformMemoryState){0};
  return pm->ops->read(pm->context);
}

uint64_t platform_memory_set_occupied(PlatformMemory *pm, uint64_t target_bytes,
                                      uint64_t max_grow_bytes) {
  if (!pm || !pm->ops || !pm->ops->set_occupied) return 0;
  return pm->ops->set_occupied(pm->context, target_bytes, max_grow_bytes);
}

uint64_t platform_memory_release_occupied(PlatformMemory *pm, uint64_t bytes) {
  if (!pm || !pm->ops || !pm->ops->release_occupied) return 0;
  return pm->ops->release_occupied(pm->context, bytes);
}

uint64_t platform_memory_occupied_bytes(const PlatformMemory *pm) {
  if (!pm || !pm->ops || !pm->ops->occupied_bytes) return 0;
  return pm->ops->occupied_bytes(pm->context);
}

void platform_memory_raise_file_cache_floor(PlatformMemory *pm,
                                            uint64_t bytes) {
  if (!pm || !pm->ops || !pm->ops->raise_file_cache_floor) return;
  pm->ops->raise_file_cache_floor(pm->context, bytes);
}

uint64_t platform_memory_hysteresis_bytes(const PlatformMemory *pm) {
  if (!pm || pm->ops != &MACOS_OPS || !pm->context) return 0;
  const MacosPolicy *p = pm->context;
  return p->cfg.hysteresis_bytes;
}

uint64_t platform_memory_chunk_bytes(const PlatformMemory *pm) {
  if (!pm || pm->ops != &MACOS_OPS || !pm->context) return 0;
  const MacosPolicy *p = pm->context;
  return p->cfg.chunk_bytes;
}

int platform_memory_occupy_enabled(const PlatformMemory *pm) {
  if (!pm || pm->ops != &MACOS_OPS || !pm->context) return 0;
  const MacosPolicy *p = pm->context;
  return p->cfg.enable_occupy != 0;
}
