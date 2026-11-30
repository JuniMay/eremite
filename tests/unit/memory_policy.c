#include "check.h"
#include "base/clock.h"
#include "engine/memory.h"
#include "platform/memory_policy.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// Tests the layered macOS platform memory policy and its integration with
// Memory: adaptive pre-existing file-cache floor, counting growing file cache
// as available, per-chunk squeeze probing, immediate guard-pool occupation of
// released and idle headroom above reserve + hysteresis, synchronous release on
// memory_claim, and immediate yield under external memory growth, OS pressure
// or process-local compression.

static constexpr uint64_t MIB = 1ull << 20;
static constexpr uint64_t GIB = 1ull << 30;
static constexpr size_t CHUNK = 64ull << 20;
static constexpr uint64_t HYSTERESIS = 256ull << 20;

// Simulated host counters for deterministic policy testing.
static uint64_t sim_total = 128 * GIB;
static uint64_t sim_free = 40 * GIB;
static uint64_t sim_file = 12 * GIB;
static uint64_t sim_compressor = 0;
static uint64_t sim_compressions = 100;
static uint64_t sim_swapouts = 5;
static uint64_t sim_own_compressed = 0;
static SystemMemoryPressure sim_pressure = SYSTEM_MEMORY_NORMAL;
static uint64_t sim_alloc_calls = 0;
static uint64_t sim_free_calls = 0;
// When nonzero, sim_alloc_chunk models unreclaimable file-backed pages: free
// pages drain and/or compression grows while sim_file stays fixed.
static int sim_file_unreclaimable = 0;
// When nonzero, sim_alloc_chunk models macOS evicting reclaimable file cache
// directly to keep free pages steady.
static int sim_reclaim_file_first = 0;
static uint64_t sim_alloc_own_comp_bump = 0;
static uint64_t sim_alloc_sys_comp_bump = 0;
static uint64_t sim_alloc_swapout_bump = 0;

static SystemMemoryCounters sim_read_counters(void) {
  return (SystemMemoryCounters){.free = sim_free,
                                .file = sim_file,
                                .compressor = sim_compressor,
                                .swapouts = sim_swapouts,
                                .compressions = sim_compressions,
                                .total = sim_total};
}

static SystemMemoryPressure sim_read_pressure(void) { return sim_pressure; }

static uint64_t sim_read_compressed(int peak) {
  (void)peak;
  return sim_own_compressed;
}

// Simulates chunk allocation consuming free (or reclaimable file-cache) pages.
static void *sim_alloc_chunk(size_t bytes) {
  sim_alloc_calls++;
  if (sim_reclaim_file_first && !sim_file_unreclaimable && sim_file >= bytes) {
    sim_file -= bytes;
  } else if (sim_free >= bytes) {
    sim_free -= bytes;
  } else {
    uint64_t rem = bytes - sim_free;
    sim_free = 0;
    if (!sim_file_unreclaimable)
      sim_file = sim_file >= rem ? sim_file - rem : 0;
  }
  sim_own_compressed += sim_alloc_own_comp_bump;
  sim_compressor += sim_alloc_sys_comp_bump;
  sim_swapouts += sim_alloc_swapout_bump;
  return (void *)(uintptr_t)(0x1000 + sim_alloc_calls * 64);
}

// Simulates chunk release returning physical pages to free memory.
static void sim_free_chunk(void *ptr, size_t bytes) {
  (void)ptr;
  sim_free_calls++;
  sim_free += bytes;
}

int main(void) {
  // Run full deterministic lifecycle in one clean sequence with exact numbers.
  sim_total = 128 * GIB;
  sim_free = 50 * GIB;
  sim_file = 12 * GIB;
  sim_compressions = 100;
  sim_swapouts = 5;
  sim_own_compressed = 0;
  sim_pressure = SYSTEM_MEMORY_NORMAL;
  sim_alloc_calls = 0;
  sim_free_calls = 0;

  PlatformMemoryMacosConfig cfg = {.enable_occupy = 1,
                                   .chunk_bytes = CHUNK,
                                   .hysteresis_bytes = HYSTERESIS,
                                   .read_counters = sim_read_counters,
                                   .read_pressure = sim_read_pressure,
                                   .read_compressed = sim_read_compressed,
                                   .alloc_chunk = sim_alloc_chunk,
                                   .free_chunk = sim_free_chunk};
  PlatformMemory *pm = platform_memory_new_macos(&cfg);
  Memory *mem = memory_new();
  memory_set_limit(mem, 32 * GIB);
  memory_set_reserve(mem, 10 * GIB, NULL, NULL);
  memory_set_policy(mem, pm);

  MemoryAccount acc;
  memory_account_init(mem, &acc, "model", 0);
  MemorySlot model_slot, state_slot;
  memory_slot_init(&model_slot, &acc, MEMORY_MODEL, NULL, "weights", NULL,
                   NULL);
  memory_slot_set_role(&model_slot, MEMORY_ROLE_WEIGHTS);
  memory_slot_init(&state_slot, &acc, MEMORY_STATE, NULL, "states", NULL, NULL);

  uint64_t avail = 0;
  memory_read_system(mem, &avail);
  check(memory_kept_file_cache(mem) == 12 * GIB,
        "pre-existing file cache sets initial floor");
  check(avail == 50 * GIB, "available excludes pre-existing file cache");

  // File cache grows by 8 GiB into free pages and unrelated compressions rise.
  sim_free -= 8 * GIB;
  sim_file += 8 * GIB;
  sim_compressions += 1000;
  memory_read_system(mem, &avail);
  check(memory_kept_file_cache(mem) == 12 * GIB,
        "unrelated compressions do not raise file-cache floor");
  check(avail == 50 * GIB, "file cache above floor counts as available");

  // Model takes 16 GiB (sim_free 42 -> 26 GiB, available = 34 GiB).
  check(memory_claim(&model_slot, 16 * GIB, MEMORY_REQUIRED),
        "model claims 16 GiB");
  sim_free -= 16 * GIB;

  // Limit is 32 GiB -> limit_room = 16 GiB; headroom above 10.25 GiB = 23.75
  // GiB -> guard pool occupies exactly 16 GiB.
  uint64_t occ = memory_maintain(mem, 0);
  check(occ == 16 * GIB, "guard pool respects memory limit (16 GiB)");
  check(sim_file >= 12 * GIB, "pre-existing file cache is respected");

  // State claims 4 GiB: guard pool yields 4 GiB synchronously without eviction.
  check(memory_claim(&state_slot, 4 * GIB, MEMORY_REQUIRED),
        "state claims 4 GiB by taking from guard pool");
  check(memory_occupied(mem) == 12 * GIB,
        "guard pool synchronously released 4 GiB on claim");
  sim_free -= 4 * GIB;

  // State frees 4 GiB -> maintain immediately re-occupies those 4 GiB.
  memory_release(&state_slot, 4 * GIB);
  sim_free += 4 * GIB;
  occ = memory_maintain(mem, 0);
  check(occ == 16 * GIB,
        "guard pool immediately re-occupies memory after release");

  // Another app consumes 10 GiB, pushing external available below 10 GiB
  // reserve (external available was 18 GiB -> 8 GiB, shortfall 2 GiB).
  sim_free -= 10 * GIB;
  uint64_t yielded = memory_yield_if_pressured(mem);
  check(yielded == 2 * GIB && memory_occupied(mem) == 14 * GIB,
        "guard pool yields exact reserve shortfall when another app grows");

  // OS warning pressure drops all remaining guard memory immediately.
  sim_pressure = SYSTEM_MEMORY_WARNING;
  yielded = memory_yield_if_pressured(mem);
  check(yielded == 14 * GIB && memory_occupied(mem) == 0,
        "warning pressure sheds all occupied guard memory");

  // Pressure clears and pre-existing file cache drains from 12 GiB to 4 GiB.
  sim_pressure = SYSTEM_MEMORY_NORMAL;
  sim_file = 4 * GIB;
  memory_read_system(mem, &avail);
  check(memory_kept_file_cache(mem) == 4 * GIB,
        "drained file cache lowers the floor permanently");

  // Process-local compression growth under normal pressure sheds guard pool
  // proportionally without wiping the entire pool, while warning pressure
  // still drops everything immediately.
  sim_free = 30 * GIB;
  occ = memory_maintain(mem, 0);
  check(occ == 16 * GIB, "guard pool refills when pressure clears");
  sim_own_compressed = 64 * MIB;
  memory_maintain(mem, 0);
  uint64_t before_comp = memory_occupied(mem);
  sim_own_compressed = 96 * MIB;
  occ = memory_maintain(mem, 0);
  check(occ < before_comp && before_comp - occ <= 1 * GIB,
        "process-local compression growth sheds guard pool proportionally");
  sim_pressure = SYSTEM_MEMORY_WARNING;
  occ = memory_maintain(mem, 0);
  check(occ == 0, "warning pressure still sheds all remaining guard memory");
  sim_pressure = SYSTEM_MEMORY_NORMAL;

  // Unlimited-memory regression checks: small allocations, virtual minimum
  // promises, and abundant external free memory must not over-drain guard pool.
  sim_free = 50 * GIB;
  sim_file = 12 * GIB;
  sim_own_compressed = 0;
  memory_set_limit(mem, UINT64_MAX);
  memory_release(&model_slot, 16 * GIB);
  memory_shrink(&model_slot);
  occ = memory_maintain(mem, 0);
  uint64_t full_occ = occ;
  check(full_occ >= 39 * GIB, "guard pool fills idle headroom above reserve");

  // Virtual memory_set_minimum must not release guard chunks before real
  // physical claims happen.
  check(memory_set_minimum(&acc, 16 * GIB, MEMORY_REQUIRED),
        "setting account minimum succeeds");
  check(memory_occupied(mem) == full_occ,
        "virtual minimum promise keeps guard pool intact before claims");
  memory_set_minimum(&acc, 0, MEMORY_REQUIRED);

  // 128 small 8 MiB claims (1 GiB total) must release at most ~1 GiB from the
  // guard pool, not 128 * 64 MiB = 8 GiB.
  int all_small_ok = 1;
  for (int i = 0; i < 128; i++) {
    if (!memory_claim(&state_slot, 8 * MIB, MEMORY_REQUIRED)) {
      all_small_ok = 0;
      break;
    }
    sim_free -= 8 * MIB;
  }
  check(all_small_ok, "all 128 small 8 MiB claims succeed");
  uint64_t dropped = full_occ - memory_occupied(mem);
  check(dropped <= 1 * GIB + CHUNK,
        "128 x 8 MiB claims release at most 1 GiB + 1 chunk from guard pool");
  memory_release(&state_slot, 128 * 8 * MIB);
  sim_free += 128 * 8 * MIB;

  // When external free memory already leaves ample headroom above reserve
  // (no memory limit breach), claiming memory must not drain the guard pool.
  platform_memory_set_occupied(pm, 0, 0);
  sim_free = 60 * GIB;
  occ = memory_maintain(mem, 4 * GIB);
  check(occ == 4 * GIB, "bounded refill grows guard pool to 4 GiB");
  check(memory_claim(&model_slot, 4 * GIB, MEMORY_REQUIRED),
        "4 GiB claim succeeds with abundant external free memory");
  sim_free -= 4 * GIB;
  check(memory_occupied(mem) == 4 * GIB,
        "claim leaves guard pool intact when external free covers reserve");
  memory_release(&model_slot, 4 * GIB);
  memory_shrink(&model_slot);
  sim_free += 4 * GIB;

  // Platform-level probe checks: per-chunk probing reverts and raises the
  // file-cache floor on local compression, system compressor jump, or swap-out,
  // refuses to fault under low free pages or saturated compressor, and still
  // reclaims genuinely evictable file cache without raising the floor.
  platform_memory_set_occupied(pm, 0, 0);
  sim_free = 20 * GIB;
  sim_file = 1 * GIB;
  sim_compressor = 0;
  sim_own_compressed = 0;
  PlatformMemoryState ps = platform_memory_read(pm);
  check(ps.file_cache_kept == 1 * GIB,
        "platform floor lowers to 1 GiB before probe checks");
  sim_free = 100 * MIB;
  sim_file = 5 * GIB;
  sim_file_unreclaimable = 1;
  sim_alloc_own_comp_bump = 8 * MIB;
  occ = platform_memory_set_occupied(pm, 2 * CHUNK, 2 * CHUNK);
  ps = platform_memory_read(pm);
  check(occ == 0 && sim_free >= 100 * MIB && ps.file_cache_kept == 5 * GIB,
        "platform probe reverts local-compression squeeze and raises floor");
  sim_alloc_own_comp_bump = 0;

  sim_file = 1 * GIB;
  platform_memory_read(pm);
  sim_free = 100 * MIB;
  sim_file = 5 * GIB;
  sim_alloc_sys_comp_bump = 32 * MIB;
  occ = platform_memory_set_occupied(pm, 2 * CHUNK, 2 * CHUNK);
  ps = platform_memory_read(pm);
  check(occ == 0 && ps.file_cache_kept == 5 * GIB,
        "platform probe reverts system-compressor jump and raises floor");
  sim_alloc_sys_comp_bump = 0;

  sim_file = 1 * GIB;
  platform_memory_read(pm);
  sim_free = 100 * MIB;
  sim_file = 5 * GIB;
  sim_alloc_swapout_bump = 4;
  occ = platform_memory_set_occupied(pm, 2 * CHUNK, 2 * CHUNK);
  ps = platform_memory_read(pm);
  check(occ == 0 && ps.file_cache_kept == 5 * GIB,
        "platform probe reverts swap-out squeeze and raises floor");
  sim_alloc_swapout_bump = 0;

  sim_free = 16 * MIB;
  sim_compressor = 0;
  uint64_t allocs_before = sim_alloc_calls;
  occ = platform_memory_set_occupied(pm, 2 * CHUNK, 2 * CHUNK);
  check(occ == 0 && sim_alloc_calls == allocs_before,
        "platform pre-chunk gate refuses to fault when free < chunk");

  sim_free = 20 * GIB;
  sim_compressor = 48 * GIB;
  allocs_before = sim_alloc_calls;
  occ = platform_memory_set_occupied(pm, 2 * CHUNK, 2 * CHUNK);
  check(occ == 0 && sim_alloc_calls == allocs_before,
        "platform pre-chunk gate refuses to fault when compressor >= 25% RAM");

  sim_file_unreclaimable = 0;
  sim_compressor = 0;
  sim_free = 128 * MIB;
  sim_file = 4 * GIB;
  platform_memory_read(pm);
  sim_file = 20 * GIB;
  sim_reclaim_file_first = 1;
  occ = platform_memory_set_occupied(pm, 4 * GIB, 4 * GIB);
  ps = platform_memory_read(pm);
  check(occ == 4 * GIB && sim_file == 16 * GIB && ps.file_cache_kept == 4 * GIB,
        "platform probe reclaims evictable file cache without raising floor");
  sim_reclaim_file_first = 0;

  // Regression A: unreclaimable active file-backed pages must not let
  // memory_maintain drain free memory when OS pressure stays NORMAL. Raising
  // the floor on probe squeeze must also expose the reserve shortfall and shed.
  platform_memory_set_occupied(pm, 0, 0);
  memory_set_limit(mem, 105 * GIB);
  memory_set_reserve(mem, 2 * GIB, NULL, NULL);
  sim_free = 20 * GIB;
  sim_file = 1 * GIB;
  sim_own_compressed = 0;
  sim_file_unreclaimable = 0;
  sim_alloc_own_comp_bump = 0;
  sim_alloc_swapout_bump = 0;
  memory_read_system(mem, &avail);
  check(memory_kept_file_cache(mem) == 1 * GIB,
        "floor lowers to 1 GiB before unreclaimable file growth");
  occ = memory_maintain(mem, 10 * GIB);
  check(occ == 10 * GIB, "guard pool occupies 10 GiB in calm memory");
  sim_free = 100 * MIB;
  sim_file = 5 * GIB;
  sim_file_unreclaimable = 1;
  sim_alloc_own_comp_bump = 8 * MIB;
  occ = memory_maintain(mem, 2 * CHUNK);
  check(sim_free >= 100 * MIB,
        "probe into unreclaimable file cache never drains free memory");
  check(memory_kept_file_cache(mem) == 5 * GIB,
        "unreclaimable file cache raises file-cache floor to observed file");
  check(occ < 10 * GIB,
        "raising floor exposes reserve shortfall and sheds guard memory");
  sim_file_unreclaimable = 0;
  sim_alloc_own_comp_bump = 0;

  // Regression A2: system VM compressor jump (>= 16 MiB) or swap-out during a
  // single guard chunk via memory_maintain also reverts, raises the floor, and
  // sheds to restore reserve.
  platform_memory_set_occupied(pm, 0, 0);
  sim_free = 20 * GIB;
  sim_file = 1 * GIB;
  sim_compressor = 0;
  sim_own_compressed = 0;
  check(memory_claim(&state_slot, 64 * MIB, MEMORY_REQUIRED),
        "claim before release resets backoff");
  memory_release(&state_slot, 64 * MIB);
  memory_read_system(mem, &avail);
  occ = memory_maintain(mem, 10 * GIB);
  check(occ == 10 * GIB, "guard pool holds 10 GiB before sys-compressor probe");
  sim_free = 100 * MIB;
  sim_file = 5 * GIB;
  sim_file_unreclaimable = 1;
  sim_alloc_sys_comp_bump = 32 * MIB;
  occ = memory_maintain(mem, 2 * CHUNK);
  check(memory_kept_file_cache(mem) == 5 * GIB && occ < 10 * GIB,
        "system compressor jump during chunk probe reverts and raises floor");
  sim_alloc_sys_comp_bump = 0;
  platform_memory_set_occupied(pm, 0, 0);
  sim_free = 20 * GIB;
  sim_file = 1 * GIB;
  sim_compressor = 0;
  sim_file_unreclaimable = 0;
  check(memory_claim(&state_slot, 64 * MIB, MEMORY_REQUIRED),
        "claim before swapout probe");
  memory_release(&state_slot, 64 * MIB);
  memory_read_system(mem, &avail);
  occ = memory_maintain(mem, 10 * GIB);
  sim_free = 100 * MIB;
  sim_file = 5 * GIB;
  sim_file_unreclaimable = 1;
  sim_alloc_swapout_bump = 4;
  occ = memory_maintain(mem, 2 * CHUNK);
  check(memory_kept_file_cache(mem) == 5 * GIB && occ < 10 * GIB,
        "swap-out during chunk probe reverts and raises floor");
  sim_file_unreclaimable = 0;
  sim_alloc_swapout_bump = 0;

  // Regression B: compression shed must not sawtooth back into growth on the
  // very next tick once munmap lowers process_compressed back to 0.
  platform_memory_set_occupied(pm, 0, 0);
  sim_free = 20 * GIB;
  sim_file = 4 * GIB;
  sim_own_compressed = 0;
  memory_read_system(mem, &avail);
  occ = memory_maintain(mem, 10 * GIB);
  check(occ == 10 * GIB, "guard pool holds 10 GiB before sawtooth test");
  sim_free = 2 * GIB + 100 * MIB;
  sim_own_compressed = 32 * MIB;
  uint64_t after_shed = memory_maintain(mem, 2 * CHUNK);
  check(after_shed < 10 * GIB, "compression delta sheds guard chunks");
  sim_own_compressed = 0;
  allocs_before = sim_alloc_calls;
  uint64_t after_next = memory_maintain(mem, 2 * CHUNK);
  check(sim_alloc_calls == allocs_before && after_next == after_shed,
        "tick after compression shed does not sawtooth back into allocation");

  // Regression C: critically low free memory (< 1 chunk) under saturated
  // compressor (48 GiB / 128 GiB) refuses to fault new chunks, raises the
  // floor, and sheds to restore reserve even under NORMAL OS pressure.
  platform_memory_set_occupied(pm, 0, 0);
  sim_free = 20 * GIB;
  sim_file = 1 * GIB;
  sim_compressor = 0;
  sim_own_compressed = 0;
  memory_read_system(mem, &avail);
  occ = memory_maintain(mem, 10 * GIB);
  check(occ == 10 * GIB, "guard pool holds 10 GiB before low-free check");
  sim_free = 16 * MIB;
  sim_file = 5 * GIB;
  sim_compressor = 48 * GIB;
  sim_file_unreclaimable = 1;
  allocs_before = sim_alloc_calls;
  occ = memory_maintain(mem, 2 * CHUNK);
  check(sim_alloc_calls == allocs_before,
        "critically low free memory refuses to fault new guard chunks");
  check(
      memory_kept_file_cache(mem) == 5 * GIB && occ <= 10 * GIB - 1900 * MIB,
      "low free under saturated compressor raises floor and restores reserve");
  sim_file_unreclaimable = 0;
  sim_compressor = 0;

  // Positive check: genuinely reclaimable file cache above the floor still
  // reclaims cleanly through memory_maintain without raising the floor.
  platform_memory_set_occupied(pm, 0, 0);
  sim_free = 128 * MIB;
  sim_file = 4 * GIB;
  sim_own_compressed = 0;
  memory_read_system(mem, &avail);
  check(memory_kept_file_cache(mem) == 4 * GIB,
        "file-cache floor lowers back to 4 GiB when file cache drains");
  sim_file = 20 * GIB;
  sim_reclaim_file_first = 1;
  check(memory_claim(&state_slot, 64 * MIB, MEMORY_REQUIRED),
        "small claim before release");
  memory_release(&state_slot, 64 * MIB);
  occ = memory_maintain(mem, 4 * GIB);
  check(occ == 4 * GIB && sim_file == 16 * GIB,
        "guard pool still reclaims genuinely evictable macOS file cache");
  check(memory_kept_file_cache(mem) == 4 * GIB,
        "clean file-cache reclamation keeps floor unchanged");
  sim_reclaim_file_first = 0;

  platform_memory_free(pm);
  free(mem);

  // Real macOS anonymous mmap + PRNG chunk check (128 MiB): fast and
  // incompressible (high byte variety, no all-zero blocks).
  PlatformMemoryMacosConfig real_cfg = {
      .enable_occupy = 1, .chunk_bytes = CHUNK, .max_occupy_bytes = 2 * CHUNK};
  PlatformMemory *real_pm = platform_memory_new_macos(&real_cfg);
  double t0 = now();
  uint64_t real_occ = platform_memory_set_occupied(real_pm, 2 * CHUNK, 0);
  double elapsed = now() - t0;
  check(real_occ == 2 * CHUNK,
        "real macOS policy allocates and faults 128 MiB guard pool");
  uint64_t real_freed = platform_memory_release_occupied(real_pm, 2 * CHUNK);
  check(real_freed == 2 * CHUNK && platform_memory_occupied_bytes(real_pm) == 0,
        "real macOS policy releases all guard chunks cleanly");
  printf("real guard pool 128 MiB faulted in %.2f ms\n", elapsed * 1e3);
  platform_memory_free(real_pm);

  // Reaching max_occupy_bytes must not be mistaken for a squeeze probe stop
  // or build false squeeze_backoff that blocks later refills.
  sim_free = 20 * GIB;
  sim_file = 4 * GIB;
  sim_compressor = 0;
  sim_own_compressed = 0;
  sim_pressure = SYSTEM_MEMORY_NORMAL;
  PlatformMemoryMacosConfig cap_cfg = {.enable_occupy = 1,
                                       .chunk_bytes = CHUNK,
                                       .hysteresis_bytes = HYSTERESIS,
                                       .max_occupy_bytes = 2 * GIB,
                                       .read_counters = sim_read_counters,
                                       .read_pressure = sim_read_pressure,
                                       .read_compressed = sim_read_compressed,
                                       .alloc_chunk = sim_alloc_chunk,
                                       .free_chunk = sim_free_chunk};
  PlatformMemory *cap_pm = platform_memory_new_macos(&cap_cfg);
  Memory *cap_mem = memory_new();
  memory_set_limit(cap_mem, 105 * GIB);
  memory_set_reserve(cap_mem, 2 * GIB, NULL, NULL);
  memory_set_policy(cap_mem, cap_pm);
  check(memory_maintain(cap_mem, 0) == 2 * GIB,
        "capped guard pool fills up to max_occupy_bytes");
  check(memory_maintain(cap_mem, 2 * CHUNK) == 2 * GIB,
        "capped guard pool stays at max_occupy_bytes on later ticks");
  platform_memory_set_occupied(cap_pm, 1 * GIB, 0);
  sim_free = 2 * GIB + 512 * MIB;
  check(memory_maintain(cap_mem, 4 * CHUNK) == 1 * GIB + 256 * MIB,
        "hitting max_occupy_bytes does not build false squeeze backoff");
  platform_memory_free(cap_pm);
  free(cap_mem);
  return failures != 0;
}
