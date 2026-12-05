#include "gpu/gpu.h"
#include "base/error.h"
#include "engine/memory.h"
#include <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// Calls Metal in Objective-C; the rest of the file is C. Metal objects are
// retained and released by hand.

extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *);

static constexpr int MAX_KERNELS = 512;

// Metal allows at most 32 residency sets per command queue.
static constexpr uint32_t RESIDENCY_SETS = 32;

// Marks a table entry whose buffer was removed. Searches go past it, and a
// rebuild of the table leaves it out.
#define REMOVED_BUFFER ((id)1)

// A wait for a signal ends the program after a minute by default. Nothing was
// measured to pick a minute: it only needs to be far longer than any command
// buffer runs, so that only a failed command buffer or a stopped GPU ends it.
static constexpr uint64_t DEFAULT_SIGNAL_TIMEOUT_MS = 60000;

// The thread state changes that a GPU keeps, for splitting its idle times. The
// idle times are counted whenever command buffers are checked, which happens
// far more often than this many changes.
static constexpr uint64_t THREAD_CHANGES = 1 << 16;

// The clock keeper's kernel. Each of its threads runs iters multiply-adds in a
// row. The write that never happens keeps the compiler from dropping the loop.
static const char SPIN_SOURCE[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void spin(constant uint &iters [[buffer(0)]],\n"
    "                 device float *out [[buffer(1)]],\n"
    "                 uint t [[thread_position_in_grid]]) {\n"
    "  float x = float(t);\n"
    "  for (uint i = 0; i < iters; i++) x = fma(x, 1.0000001f, 0.5f);\n"
    "  if (x == 1.2345f) out[0] = x;\n"
    "}\n";

// The clock keeper times spins of 200,000 iterations, which take about 2.7 ms
// on an M5 Max. The clock rises over tens of milliseconds of work, so the
// spins repeat until the fastest has not improved by 1% in 5 runs, or 100
// runs have passed. Nothing was measured to pick these numbers.
static constexpr uint32_t TIMED_ITERATIONS = 200000;
static constexpr double IMPROVEMENT = 0.99;
static constexpr int STALE_RUNS = 5, MOST_RUNS = 100;

// One simdgroup, 32 threads, runs the spin: a sliver of one GPU core.
static constexpr unsigned long SPIN_THREADS = 32;

struct GpuClockKeeper {
  Gpu *gpu;
  // Its own queue, so that a command buffer open in the main queue does not
  // hold the spins back.
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> spin;
  // The buffer the kernel could write to.
  Buf out;
  // Seconds per iteration of the kernel, at a raised clock.
  double iteration_seconds;
  // The last spin committed, retained.
  id<MTLCommandBuffer> last;
};

struct GpuEvent {
  Gpu *gpu;
  id<MTLSharedEvent> event;
  // The last value given out.
  uint64_t signaled;
  // Last value and target registered with notifyListener to avoid duplicate
  // listener callbacks across wakeups.
  uint64_t notified_value;
  ThreadsEvent *notified_target;
};

// A committed command buffer that is not checked yet, and its number.
typedef struct {
  id<MTLCommandBuffer> buffer;
  uint64_t number;
  // Waiter event already registered for this command buffer's completion.
  ThreadsEvent *notified_target;
} Committed;

// A buffer marked to be freed. It is freed when every command buffer with a
// number up to after has finished.
typedef struct {
  Buf b;
  uint64_t after;
} MarkedBuffer;

// A change of the committing thread's state, and when it happened.
typedef struct {
  double t;
  int state;
} ThreadChange;

// A residency set, and the bytes of the buffers in it.
typedef struct {
  id<MTLResidencySet> set;
  uint64_t bytes;
} ResidencySet;

// An entry of the table of resident buffers.
typedef struct {
  // The Metal buffer; null if the entry is empty.
  id<MTLBuffer> buffer;
  // The bytes the buffer takes, and its residency set.
  uint64_t bytes;
  uint32_t set;
} ResidentBuffer;

struct Gpu {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
  // The kernels' pipelines and names.
  id<MTLComputePipelineState> pipes[MAX_KERNELS];
  const char *names[MAX_KERNELS];
  int npipes;
  // Committed command buffers not yet checked, oldest first. Each stays
  // retained until it is checked, so that the autorelease pool can be drained
  // while it runs.
  Committed *done;
  int ndone, done_cap;
  // The command buffers begun, which is also the last number given to one,
  // and the numbers of the open ones: begun but not committed yet.
  uint64_t begun;
  uint64_t *open;
  int nopen, open_cap;
  // The open command buffers that were begun in the queue.
  int open_in_queue;
  // The buffers marked to be freed, which wait for command buffers to finish.
  MarkedBuffer *marked;
  int nmarked, marked_cap;
  // The last committed command buffer, and its number.
  id<MTLCommandBuffer> last;
  uint64_t last_number;
  // The autorelease pool.
  void *pool;
  // The residency sets. Buffers are spread over several sets, since one very
  // large set made the GPU about ten times slower.
  ResidencySet residency[RESIDENCY_SETS];
  // The sets made, and one bit for each set changed since its last commit.
  uint32_t nresidency, residency_changed;
  // The most bytes a set holds.
  uint64_t residency_set_bytes;
  // The resident buffers, in a table of 2^resident_bits entries. The table is
  // keyed by the Metal buffer, so views of a buffer share its entry. Each
  // buffer has a start entry; if that is taken, the buffer goes in the next
  // free entry after it.
  ResidentBuffer *resident;
  uint32_t resident_bits;
  // The resident buffers, and the entries that are not empty: theirs and the
  // removed ones.
  size_t resident_buffers, resident_filled;
  // How long a wait for a signal lasts before it ends the program.
  uint64_t signal_timeout_ms;
  // The GPU's times, and when the last checked command buffer ended on the
  // GPU: 0 after a sync.
  GpuTimes times;
  double checked_end;
  // The committing thread's state changes, in a ring of THREAD_CHANGES made at
  // the first change, on the clock of the command buffers' GPU start and end
  // times. The changes recorded, and the first one that the next idle time
  // may need.
  ThreadChange *changes;
  uint64_t nchanges, idle_from;
  // The thread's state, and when it began; 0 before the first change.
  int thread_state;
  double thread_since;
  // Shared-event listener, serial notify queue, and concurrent wait queue for
  // multi-pass GPU completion notifications without per-commit handler cost.
  MTLSharedEventListener *listener;
  dispatch_queue_t notify_queue;
  dispatch_queue_t wait_queue;
};

// Returns the bits of the smallest table that count resident buffers fill at
// most half of.
static uint32_t table_bits(size_t count) {
  uint32_t bits = 0;
  while (((size_t)1 << bits) < 2 * count) bits++;
  return bits;
}

// Makes room for one more item in a list. items holds count items of size
// bytes and has room for *capacity of them. When it is full, its room doubles,
// and the list may move. Returns the list.
static void *room_for_one_more(void *items, int count, int *capacity,
                               size_t size) {
  if (count < *capacity) return items;
  *capacity = *capacity ? 2 * *capacity : 1;
  items = realloc(items, (size_t)*capacity * size);
  if (!items) die("out of memory");
  return items;
}

static const char *describe(NSError *err) {
  return [[err localizedDescription] UTF8String];
}

Gpu *gpu_new(const char *source, size_t len) {
  Gpu *gpu = xmalloc(sizeof *gpu);
  *gpu = (Gpu){0};
  gpu->pool = objc_autoreleasePoolPush();
  gpu->device = MTLCreateSystemDefaultDevice();
  if (!gpu->device) die("no Metal device");
  gpu->queue = [gpu->device newCommandQueue];
  gpu->signal_timeout_ms = DEFAULT_SIGNAL_TIMEOUT_MS;
  // A set holds a twentieth of the working set, so 20 sets cover it, within
  // Metal's limit of 32.
  gpu->residency_set_bytes = [gpu->device recommendedMaxWorkingSetSize] / 20;
  gpu->resident_bits = table_bits(0);
  gpu->resident =
      xmalloc(((size_t)1 << gpu->resident_bits) * sizeof *gpu->resident);
  MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
  [opts setMathMode:MTLMathModeSafe];  // IEEE: no fast math
  [opts setLanguageVersion:MTLLanguageVersion4_1];  // for tensors
  char *src = xmalloc(len + 1);
  memcpy(src, source, len);
  src[len] = 0;
  NSError *err = nil;
  gpu->library =
      [gpu->device newLibraryWithSource:[NSString stringWithUTF8String:src]
                                options:opts
                                  error:&err];
  if (!gpu->library) die("Metal compile: %s", describe(err));
  free(src);
  dispatch_queue_attr_t notify_attr = dispatch_queue_attr_make_with_qos_class(
      DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
  gpu->notify_queue = dispatch_queue_create("eremite.gpu.notify", notify_attr);
  gpu->listener =
      [[MTLSharedEventListener alloc] initWithDispatchQueue:gpu->notify_queue];
  dispatch_queue_attr_t wait_attr = dispatch_queue_attr_make_with_qos_class(
      DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INTERACTIVE, 0);
  gpu->wait_queue = dispatch_queue_create("eremite.gpu.wait", wait_attr);
  return gpu;
}

int gpu_find_kernel(Gpu *gpu, const char *name) {
  for (int i = 0; i < gpu->npipes; i++)
    if (!strcmp(gpu->names[i], name)) return i;
  if (gpu->npipes == MAX_KERNELS) die("more than %d kernels", MAX_KERNELS);
  id<MTLFunction> fn =
      [gpu->library newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!fn) die("no kernel %s", name);
  NSError *err = nil;
  id<MTLComputePipelineState> p =
      [gpu->device newComputePipelineStateWithFunction:fn error:&err];
  if (!p) die("pipeline %s: %s", name, describe(err));
  char *owned_name = strdup(name);
  if (!owned_name) die("out of memory copying kernel name %s", name);
  gpu->names[gpu->npipes] = owned_name;
  gpu->pipes[gpu->npipes] = p;
  return gpu->npipes++;
}

size_t gpu_round_up_to_pages(size_t size) {
  size_t page = (size_t)getpagesize();
  if (size > SIZE_MAX - page + 1) die("GPU allocation size overflow");
  return (size + page - 1) / page * page;
}

// A buffer counted in slot, admitted in mode. With waits set, a refused
// buffer waits while released memory comes back (memory_wait_for_claim).
// Without an object when it does not fit.
static Buf allocate(Gpu *gpu, MemorySlot *slot, size_t size,
                    MemoryAdmission mode, int waits) {
  if (!slot) die("a GPU buffer of %zu bytes without a memory slot", size);
  Buf b = {0};
  b.gpu = gpu;
  b.allocated = gpu_round_up_to_pages(size);
  b.memory = slot;
  if (!(waits ? memory_wait_for_claim(slot, b.allocated)
              : memory_claim(slot, b.allocated, mode)))
    return (Buf){0};
  id<MTLBuffer> buffer =
      [gpu->device newBufferWithLength:size
                               options:MTLResourceStorageModeShared];
  if (!buffer) die("cannot allocate %zu bytes on the GPU", size);
  b.obj = buffer;
  b.ptr = [buffer contents];
  b.address = [buffer gpuAddress];
  b.size = size;
  return b;
}

Buf gpu_try_alloc_required(Gpu *gpu, MemorySlot *slot, size_t size) {
  return allocate(gpu, slot, size, MEMORY_REQUIRED, 1);
}

Buf gpu_alloc(Gpu *gpu, MemorySlot *slot, size_t size) {
  Buf b = gpu_try_alloc_required(gpu, slot, size);
  if (!b.obj) die("%zu bytes of model memory do not fit", size);
  return b;
}

Buf gpu_try_alloc(Gpu *gpu, MemorySlot *slot, size_t size,
                  MemoryAdmission mode) {
  return allocate(gpu, slot, size, mode, 0);
}

uint64_t gpu_recommended_working_set(Gpu *gpu) {
  return [gpu->device recommendedMaxWorkingSetSize];
}

void gpu_free(Buf *b) {
  if (b->obj) {
    gpu_set_resident(b, 0);
    [(id)b->obj release];
    if (b->memory) memory_release(b->memory, b->allocated);
  }
  memset(b, 0, sizeof *b);
}

// Returns the entry of buffer in the table, or else the entry it would take:
// the first removed entry on the way, or the empty entry that ends the search.
// Metal buffer objects are 16-byte aligned, so the start entry comes from the
// address without its low 4 bits.
static size_t resident_entry(const Gpu *gpu, id<MTLBuffer> buffer) {
  size_t mask = ((size_t)1 << gpu->resident_bits) - 1;
  size_t at = ((uintptr_t)buffer >> 4) & mask, removed = SIZE_MAX;
  for (; gpu->resident[at].buffer; at = (at + 1) & mask) {
    if (gpu->resident[at].buffer == buffer) return at;
    if (gpu->resident[at].buffer == REMOVED_BUFFER && removed == SIZE_MAX)
      removed = at;
  }
  return removed != SIZE_MAX ? removed : at;
}

// Rebuilds the table with 2^bits entries, leaving out the removed ones.
static void rebuild_resident_table(Gpu *gpu, uint32_t bits) {
  ResidentBuffer *old = gpu->resident;
  size_t old_size = (size_t)1 << gpu->resident_bits;
  gpu->resident_bits = bits;
  gpu->resident = xmalloc(((size_t)1 << bits) * sizeof *gpu->resident);
  for (size_t i = 0; i < old_size; i++)
    if (old[i].buffer && old[i].buffer != REMOVED_BUFFER)
      gpu->resident[resident_entry(gpu, old[i].buffer)] = old[i];
  free(old);
  gpu->resident_filled = gpu->resident_buffers;
}

// Returns the set for a resident buffer of bytes: the first set that is empty
// or has room for it, or else a new set. Once all 32 sets exist, the set that
// holds the fewest bytes.
static uint32_t residency_set_for(Gpu *gpu, uint64_t bytes) {
  uint64_t most = gpu->residency_set_bytes;
  uint32_t fewest = 0;
  for (uint32_t i = 0; i < gpu->nresidency; i++) {
    uint64_t held = gpu->residency[i].bytes;
    if (!held || (held <= most && bytes <= most - held)) return i;
    if (held < gpu->residency[fewest].bytes) fewest = i;
  }
  if (gpu->nresidency == RESIDENCY_SETS) return fewest;
  MTLResidencySetDescriptor *descriptor =
      [[MTLResidencySetDescriptor alloc] init];
  NSError *err = nil;
  id<MTLResidencySet> set =
      [gpu->device newResidencySetWithDescriptor:descriptor error:&err];
  [descriptor release];
  if (!set) die("residency set: %s", describe(err));
  [gpu->queue addResidencySet:set];
  gpu->residency[gpu->nresidency].set = set;
  return gpu->nresidency++;
}

void gpu_set_resident(const Buf *b, int resident) {
  if (!b->obj) die("residency of an empty buffer");
  Gpu *gpu = b->gpu;
  id<MTLBuffer> buffer = b->obj;
  size_t at = resident_entry(gpu, buffer);
  if (resident) {
    if (gpu->resident[at].buffer == buffer) return;
    // Before the table is three quarters full, removed entries included, it
    // is rebuilt so that searches stay short: at the smallest size that the
    // resident buffers, this one included, fill at most half of.
    size_t size = (size_t)1 << gpu->resident_bits;
    if ((gpu->resident_filled + 1) * 4 >= size * 3) {
      rebuild_resident_table(gpu, table_bits(gpu->resident_buffers + 1));
      at = resident_entry(gpu, buffer);
    }
    uint64_t bytes = [buffer allocatedSize];
    uint32_t set = residency_set_for(gpu, bytes);
    [gpu->residency[set].set addAllocation:buffer];
    gpu->residency[set].bytes += bytes;
    gpu->residency_changed |= 1u << set;
    if (!gpu->resident[at].buffer) gpu->resident_filled++;
    gpu->resident[at] = (ResidentBuffer){buffer, bytes, set};
    gpu->resident_buffers++;
  } else if (gpu->resident[at].buffer == buffer) {
    ResidentBuffer *entry = &gpu->resident[at];
    [gpu->residency[entry->set].set removeAllocation:buffer];
    gpu->residency[entry->set].bytes -= entry->bytes;
    gpu->residency_changed |= 1u << entry->set;
    entry->buffer = REMOVED_BUFFER;
    gpu->resident_buffers--;
  }
}

void gpu_commit_residency(Gpu *gpu) {
  for (uint32_t i = 0; i < gpu->nresidency; i++)
    if (gpu->residency_changed & (1u << i)) [gpu->residency[i].set commit];
  gpu->residency_changed = 0;
}

void gpu_set_residency_set_bytes(Gpu *gpu, uint64_t bytes) {
  gpu->residency_set_bytes = bytes;
}

GpuResidency gpu_residency(Gpu *gpu) {
  GpuResidency r = {.sets = gpu->nresidency};
  // allAllocations keeps each buffer alive until its autorelease pool is
  // drained, so its arrays get a pool of their own.
  void *pool = objc_autoreleasePoolPush();
  for (uint32_t i = 0; i < gpu->nresidency; i++) {
    id<MTLResidencySet> set = gpu->residency[i].set;
    r.buffers += (uint32_t)[set allocationCount];
    NSArray *allocations = [set allAllocations];
    uint64_t bytes = 0;
    for (unsigned long j = 0; j < [allocations count]; j++)
      bytes += [[allocations objectAtIndex:j] allocatedSize];
    r.bytes += bytes;
    if (bytes > r.largest_set) r.largest_set = bytes;
  }
  objc_autoreleasePoolPop(pool);
  return r;
}

// Opens a serial or concurrent compute encoder on buffer.
static id<MTLComputeCommandEncoder> open_encoder(id<MTLCommandBuffer> buffer,
                                                 int concurrent) {
  MTLDispatchType type =
      concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
  return [[buffer computeCommandEncoderWithDispatchType:type] retain];
}

// Begins a command buffer, in the queue or not, and starts encoding into it. An
// open command buffer keeps its Metal command buffer and encoder retained, so
// that a sync, which drains the autorelease pool, does not free them.
static GpuCommandBuffer begin(Gpu *gpu, int in_queue, int concurrent) {
  id<MTLCommandBuffer> buffer =
      [[gpu->queue commandBufferWithUnretainedReferences] retain];
  // A command buffer that is not in the queue joins it when it is committed.
  if (in_queue) [buffer enqueue];
  gpu->open = room_for_one_more(gpu->open, gpu->nopen, &gpu->open_cap,
                                sizeof *gpu->open);
  gpu->open[gpu->nopen++] = ++gpu->begun;
  gpu->open_in_queue += in_queue;
  return (GpuCommandBuffer){
      gpu,        buffer,   open_encoder(buffer, concurrent),
      gpu->begun, in_queue, concurrent,
      0,          0};
}

GpuCommandBuffer gpu_begin(Gpu *gpu) { return begin(gpu, 1, 0); }

GpuCommandBuffer gpu_begin_detached(Gpu *gpu) { return begin(gpu, 0, 0); }

GpuCommandBuffer gpu_begin_concurrent(Gpu *gpu) { return begin(gpu, 1, 1); }

GpuCommandBuffer gpu_begin_detached_concurrent(Gpu *gpu) {
  return begin(gpu, 0, 1);
}

// The encoder of a command buffer that is still being encoded.
static id<MTLComputeCommandEncoder> encoder(const GpuCommandBuffer *c) {
  if (!c->encoder) die("encoding into a command buffer after it was committed");
  return c->encoder;
}

// Emits a device-buffer barrier when a concurrent encoder has pending writes
// outside an active parallel group.
static void maybe_barrier(GpuCommandBuffer *c) {
  if (c->concurrent && c->parallel_depth == 0 && c->needs_barrier) {
    [encoder(c) memoryBarrierWithScope:MTLBarrierScopeBuffers];
    c->needs_barrier = 0;
  }
}

// Moves a committed command buffer from the open ones to done.
static void move_to_done(Gpu *gpu, id<MTLCommandBuffer> c, uint64_t number) {
  int at = 0;
  while (at < gpu->nopen && gpu->open[at] != number) at++;
  if (at == gpu->nopen)
    die("GPU: committing a command buffer that is not open");
  gpu->open[at] = gpu->open[--gpu->nopen];
  gpu->done = room_for_one_more(gpu->done, gpu->ndone, &gpu->done_cap,
                                sizeof *gpu->done);
  gpu->done[gpu->ndone++] = (Committed){[c retain], number, NULL};
  gpu->last = c;
  gpu->last_number = number;
}

void gpu_commit(GpuCommandBuffer *c) {
  if (!c->buffer) die("committing a command buffer twice");
  if (c->parallel_depth != 0)
    die("committing a command buffer with an open parallel group");
  id<MTLComputeCommandEncoder> ending = encoder(c);
  [ending endEncoding];
  [ending release];
  id<MTLCommandBuffer> buffer = c->buffer;
  [buffer commit];
  move_to_done(c->gpu, buffer, c->number);
  c->gpu->open_in_queue -= c->in_queue;
  [buffer release];
  c->buffer = NULL;
  c->encoder = NULL;
  c->concurrent = 0;
  c->parallel_depth = 0;
  c->needs_barrier = 0;
}

void gpu_barrier(GpuCommandBuffer *c) {
  id<MTLComputeCommandEncoder> enc = encoder(c);
  if (c->concurrent && c->needs_barrier) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    c->needs_barrier = 0;
  }
}

void gpu_parallel_begin(GpuCommandBuffer *c) {
  id<MTLComputeCommandEncoder> enc = encoder(c);
  if (c->concurrent && c->parallel_depth == 0 && c->needs_barrier) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    c->needs_barrier = 0;
  }
  c->parallel_depth++;
}

void gpu_parallel_end(GpuCommandBuffer *c) {
  (void)encoder(c);
  if (c->parallel_depth <= 0) die("ending a parallel group that was not begun");
  c->parallel_depth--;
}

void gpu_select_kernel(GpuCommandBuffer *c, int k) {
  if (k < 0 || k >= c->gpu->npipes) die("no kernel number %d", k);
  [encoder(c) setComputePipelineState:c->gpu->pipes[k]];
}

void gpu_bind_buffer(GpuCommandBuffer *c, int idx, const Buf *b, size_t off) {
  [encoder(c) setBuffer:b->obj offset:b->off + off atIndex:(unsigned long)idx];
}

void gpu_copy_bytes(GpuCommandBuffer *c, int idx, const void *p, size_t n) {
  [encoder(c) setBytes:p length:n atIndex:(unsigned long)idx];
}

void gpu_declare_read(GpuCommandBuffer *c, const Buf *b) {
  [encoder(c) useResource:b->obj usage:MTLResourceUsageRead];
}

void gpu_run_kernel(GpuCommandBuffer *c, uint32_t groups_x, uint32_t groups_y,
                    uint32_t groups_z, uint32_t threads_x, uint32_t threads_y,
                    uint32_t threads_z) {
  maybe_barrier(c);
  [encoder(c)
       dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, groups_z)
      threadsPerThreadgroup:MTLSizeMake(threads_x, threads_y, threads_z)];
  if (c->concurrent) c->needs_barrier = 1;
}

void gpu_run_kernel_indirect(GpuCommandBuffer *c, const Buf *indirect,
                             size_t off, uint32_t threads_x, uint32_t threads_y,
                             uint32_t threads_z) {
  maybe_barrier(c);
  [encoder(c)
      dispatchThreadgroupsWithIndirectBuffer:indirect->obj
                        indirectBufferOffset:indirect->off + off
                       threadsPerThreadgroup:MTLSizeMake(threads_x, threads_y,
                                                         threads_z)];
  if (c->concurrent) c->needs_barrier = 1;
}

GpuEvent *gpu_event_new(Gpu *gpu) {
  GpuEvent *event = xmalloc(sizeof *event);
  *event = (GpuEvent){gpu, [gpu->device newSharedEvent], 0, 0, NULL};
  return event;
}

void gpu_event_free(GpuEvent *event) {
  [event->event release];
  free(event);
}

uint64_t gpu_signal(GpuCommandBuffer *c, GpuEvent *event) {
  if (event->gpu != c->gpu) die("GPU: a signal on an event of another GPU");
  if (c->parallel_depth != 0)
    die("GPU: signaling inside an open parallel group");
  id<MTLComputeCommandEncoder> ending = encoder(c);
  [ending endEncoding];
  [ending release];
  id<MTLCommandBuffer> buffer = c->buffer;
  [buffer encodeSignalEvent:event->event value:++event->signaled];
  c->encoder = open_encoder(buffer, c->concurrent);
  c->needs_barrier = 0;
  return event->signaled;
}

// Returns the number of the oldest unfinished command buffer: one that is open,
// or committed but not checked yet. With none, returns the next number.
static uint64_t oldest_unfinished(const Gpu *gpu) {
  uint64_t oldest = gpu->begun + 1;
  for (int i = 0; i < gpu->nopen; i++)
    if (gpu->open[i] < oldest) oldest = gpu->open[i];
  for (int i = 0; i < gpu->ndone; i++)
    if (gpu->done[i].number < oldest) oldest = gpu->done[i].number;
  return oldest;
}

// Frees the marked buffers whose command buffers have all finished, committing
// any residency-set removals they triggered.
static void free_marked(Gpu *gpu) {
  uint64_t oldest = oldest_unfinished(gpu);
  int kept = 0, freed_any = 0;
  for (int i = 0; i < gpu->nmarked; i++)
    if (gpu->marked[i].after >= oldest)
      gpu->marked[kept++] = gpu->marked[i];
    else
      gpu_free(&gpu->marked[i].b), freed_any = 1;
  gpu->nmarked = kept;
  if (freed_any && gpu->residency_changed) gpu_commit_residency(gpu);
}

void gpu_mark_to_free(Buf *b) {
  if (!b->obj) return;
  Gpu *gpu = b->gpu;
  // Only command buffers that exist now can use the buffer, since the caller
  // gives it up here and cannot put it in a later one. So the buffer waits for
  // every command buffer numbered up to the last one begun.
  uint64_t after = gpu->begun;
  if (oldest_unfinished(gpu) > after) {
    gpu_free(b);
    return;
  }
  gpu->marked = room_for_one_more(gpu->marked, gpu->nmarked, &gpu->marked_cap,
                                  sizeof *gpu->marked);
  gpu->marked[gpu->nmarked++] = (MarkedBuffer){*b, after};
  memset(b, 0, sizeof *b);
}

// The host's clock, which Metal's GPU start and end times also use.
static double host_seconds(void) {
  return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

void gpu_set_thread_state(Gpu *gpu, int state) {
  if (state < 0 || state >= GPU_THREAD_STATES)
    die("GPU: thread state %d out of range", state);
  if (state == gpu->thread_state && gpu->thread_since) return;
  double t = host_seconds();
  if (gpu->thread_since)
    gpu->times.thread_seconds[gpu->thread_state] += t - gpu->thread_since;
  if (!gpu->changes)
    gpu->changes = xmalloc(THREAD_CHANGES * sizeof *gpu->changes);
  gpu->changes[gpu->nchanges++ % THREAD_CHANGES] = (ThreadChange){t, state};
  gpu->thread_state = state, gpu->thread_since = t;
}

// Splits the GPU's idle time from a to b by the thread's states then.
static void idle_between(Gpu *gpu, double a, double b) {
  if (!gpu->nchanges) return;
  // Changes older than the ring were overwritten.
  if (gpu->nchanges - gpu->idle_from > THREAD_CHANGES)
    gpu->idle_from = gpu->nchanges - THREAD_CHANGES;
  while (gpu->idle_from + 1 < gpu->nchanges &&
         gpu->changes[(gpu->idle_from + 1) % THREAD_CHANGES].t <= a)
    gpu->idle_from++;
  for (uint64_t k = gpu->idle_from; k < gpu->nchanges; k++) {
    const ThreadChange *change = &gpu->changes[k % THREAD_CHANGES];
    double from = change->t, to = k + 1 < gpu->nchanges
                                      ? gpu->changes[(k + 1) % THREAD_CHANGES].t
                                      : b;
    if (from < a) from = a;
    if (to > b) to = b;
    if (to > from) gpu->times.idle_by_state[change->state] += to - from;
    if (to >= b) break;
  }
}

// Orders GPU run times by their start.
static int by_start(const void *a, const void *b) {
  double x = ((const double *)a)[0], y = ((const double *)b)[0];
  return (x > y) - (x < y);
}

// Checks the first count command buffers of done, all finished. Ends the
// program on an error.
static void check_finished(Gpu *gpu, int count) {
  if (!count) return;
  double (*runs)[2] = xmalloc((size_t)count * sizeof *runs);
  for (int i = 0; i < count; i++) {
    id<MTLCommandBuffer> c = gpu->done[i].buffer;
    if ([c status] == MTLCommandBufferStatusError)
      die("GPU: %s", describe([c error]));
    runs[i][0] = [c GPUStartTime];
    runs[i][1] = [c GPUEndTime];
    if (c == gpu->last) gpu->last = nil;
    [c release];
  }
  // The GPU's busy time is the union of the runs; idle time is the gaps
  // between them, from the end of the last run checked before.
  qsort(runs, (size_t)count, sizeof *runs, by_start);
  double end = gpu->checked_end;
  for (int i = 0; i < count; i++) {
    double start = runs[i][0] > end ? runs[i][0] : end;
    if (end && runs[i][0] > end) {
      gpu->times.idle_seconds += runs[i][0] - end;
      idle_between(gpu, end, runs[i][0]);
    }
    if (runs[i][1] > start) gpu->times.busy_seconds += runs[i][1] - start;
    if (runs[i][1] > end) end = runs[i][1];
  }
  gpu->checked_end = end;
  free(runs);
  gpu->ndone -= count;
  memmove(gpu->done, gpu->done + count, (size_t)gpu->ndone * sizeof *gpu->done);
  free_marked(gpu);
}

// Commits a spin of iterations on the clock keeper's queue.
static id<MTLCommandBuffer> spin(GpuClockKeeper *keeper, uint32_t iterations) {
  id<MTLCommandBuffer> c = [keeper->queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
  [e setComputePipelineState:keeper->spin];
  [e setBytes:&iterations length:sizeof iterations atIndex:0];
  [e setBuffer:keeper->out.obj offset:0 atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(SPIN_THREADS, 1, 1)];
  [e endEncoding];
  [c commit];
  return c;
}

GpuClockKeeper *gpu_clock_keeper_new(Gpu *gpu, MemorySlot *slot) {
  GpuClockKeeper *keeper = xmalloc(sizeof *keeper);
  *keeper =
      (GpuClockKeeper){.gpu = gpu, .queue = [gpu->device newCommandQueue]};
  NSError *err = nil;
  id<MTLLibrary> library = [gpu->device
      newLibraryWithSource:[NSString stringWithUTF8String:SPIN_SOURCE]
                   options:nil
                     error:&err];
  if (!library) die("Metal compile of the spin kernel: %s", describe(err));
  id<MTLFunction> function = [library newFunctionWithName:@"spin"];
  keeper->spin = [gpu->device newComputePipelineStateWithFunction:function
                                                            error:&err];
  [function release];
  [library release];
  if (!keeper->spin) die("pipeline of the spin kernel: %s", describe(err));
  keeper->out = gpu_alloc(gpu, slot, sizeof(float));
  void *pool = objc_autoreleasePoolPush();
  double fastest = INFINITY;
  for (int run = 0, stale = 0; run < MOST_RUNS && stale < STALE_RUNS; run++) {
    id<MTLCommandBuffer> c = spin(keeper, TIMED_ITERATIONS);
    [c waitUntilCompleted];
    double t = [c GPUEndTime] - [c GPUStartTime];
    stale = t > 0 && t < fastest * IMPROVEMENT ? 0 : stale + 1;
    if (t > 0 && t < fastest) fastest = t;
  }
  objc_autoreleasePoolPop(pool);
  if (fastest == INFINITY) die("cannot time the GPU's spin kernel");
  keeper->iteration_seconds = fastest / TIMED_ITERATIONS;
  return keeper;
}

void gpu_keep_clock_up(GpuClockKeeper *keeper, double seconds) {
  double iterations = seconds / keeper->iteration_seconds;
  if (iterations > UINT32_MAX) iterations = UINT32_MAX;
  id<MTLCommandBuffer> c = spin(keeper, (uint32_t)iterations);
  [keeper->last release];
  keeper->last = [c retain];
}

void gpu_wait_for_clock_keeper(GpuClockKeeper *keeper) {
  // The queue runs its spins in order, so the last one finishes last.
  [keeper->last waitUntilCompleted];
}

// Ends the program if a committed command buffer that is not checked yet
// failed.
static void check_errors(const Gpu *gpu) {
  for (int i = 0; i < gpu->ndone; i++)
    if ([gpu->done[i].buffer status] == MTLCommandBufferStatusError)
      die("GPU: %s", describe([gpu->done[i].buffer error]));
}

// Ends the program for a value not signaled in time: with the error of a
// failed command buffer if there is one, since its signals never come.
static void unsignaled(Gpu *gpu, uint64_t value) {
  check_errors(gpu);
  die("GPU: value %llu not signaled in %.1f s", (unsigned long long)value,
      gpu->signal_timeout_ms / 1000.0);
}

void gpu_wait_signal(GpuEvent *event, uint64_t value) {
  if (value > event->signaled)
    die("GPU: waiting for value %llu, which the event never gave out",
        (unsigned long long)value);
  if (![event->event waitUntilSignaledValue:value
                                  timeoutMS:event->gpu->signal_timeout_ms])
    unsignaled(event->gpu, value);
}

int gpu_has_signaled(GpuEvent *event, uint64_t value) {
  if (value > event->signaled)
    die("GPU: checking for value %llu, which the event never gave out",
        (unsigned long long)value);
  if ([event->event signaledValue] >= value) return 1;
  check_errors(event->gpu);
  return 0;
}

void gpu_event_notify(GpuEvent *event, uint64_t value, ThreadsEvent *target) {
  if (value > event->signaled)
    die("GPU: waiting for value %llu, which the event never gave out",
        (unsigned long long)value);
  if ([event->event signaledValue] >= value) {
    threads_event_signal(target);
    return;
  }
  Gpu *gpu = event->gpu;
  for (int i = 0; i < gpu->ndone; i++)
    if ([gpu->done[i].buffer status] == MTLCommandBufferStatusError) {
      threads_event_signal(target);
      return;
    }
  if (event->notified_value != value || event->notified_target != target) {
    event->notified_value = value;
    event->notified_target = target;
    [event->event notifyListener:gpu->listener
                         atValue:value
                           block:^(id<MTLSharedEvent> e, uint64_t v) {
                             (void)e, (void)v;
                             threads_event_signal(target);
                           }];
  }
  if ([event->event signaledValue] >= value) threads_event_signal(target);
}

void gpu_set_signal_timeout(Gpu *gpu, double seconds) {
  // Metal takes whole milliseconds, at most UINT64_MAX of them.
  double milliseconds = seconds * 1000;
  gpu->signal_timeout_ms = !(milliseconds > 0)     ? 0
                           : milliseconds < 0x1p64 ? (uint64_t)milliseconds
                                                   : UINT64_MAX;
}

void gpu_sync(Gpu *gpu) {
  if (!gpu->last) {
    gpu->checked_end = 0;
    return;
  }
  [gpu->last waitUntilCompleted];
  for (int i = 0; i < gpu->ndone; i++) [gpu->done[i].buffer waitUntilCompleted];
  check_finished(gpu, gpu->ndone);
  gpu->checked_end = 0;
  gpu->last = nil;
  objc_autoreleasePoolPop(gpu->pool);
  gpu->pool = objc_autoreleasePoolPush();
}

void gpu_check_finished(Gpu *gpu) {
  int count = 0;
  while (count < gpu->ndone &&
         [gpu->done[count].buffer status] >= MTLCommandBufferStatusCompleted)
    count++;
  check_finished(gpu, count);
}

// Returns where the command buffer numbered number is in done, or -1 if it is
// checked already. Ends the program if it was never begun or is still open.
static int committed_at(const Gpu *gpu, uint64_t number) {
  if (number == 0 || number > gpu->begun)
    die("GPU: command buffer %llu was never begun", (unsigned long long)number);
  for (int i = 0; i < gpu->nopen; i++)
    if (gpu->open[i] == number)
      die("GPU: command buffer %llu is still open", (unsigned long long)number);
  for (int i = 0; i < gpu->ndone; i++)
    if (gpu->done[i].number == number) return i;
  return -1;
}

uint64_t gpu_last_committed(Gpu *gpu) { return gpu->last_number; }

int gpu_has_finished(Gpu *gpu, uint64_t number) {
  int at = committed_at(gpu, number);
  if (at < 0) return 1;
  id<MTLCommandBuffer> c = gpu->done[at].buffer;
  MTLCommandBufferStatus status = [c status];
  if (status == MTLCommandBufferStatusError)
    die("GPU: %s", describe([c error]));
  return status == MTLCommandBufferStatusCompleted;
}

void gpu_wait_until_finished(Gpu *gpu, uint64_t number) {
  int at = committed_at(gpu, number);
  if (at < 0) return;
  id<MTLCommandBuffer> c = gpu->done[at].buffer;
  [c waitUntilCompleted];
  if ([c status] == MTLCommandBufferStatusError)
    die("GPU: %s", describe([c error]));
}

void gpu_notify_finished(Gpu *gpu, uint64_t number, ThreadsEvent *target) {
  int at = committed_at(gpu, number);
  if (at < 0) {
    threads_event_signal(target);
    return;
  }
  id<MTLCommandBuffer> c = gpu->done[at].buffer;
  if ([c status] >= MTLCommandBufferStatusCompleted) {
    threads_event_signal(target);
    return;
  }
  if (gpu->done[at].notified_target == target) return;
  gpu->done[at].notified_target = target;
  [c retain];
  dispatch_async(gpu->wait_queue, ^{
    [c waitUntilCompleted];
    [c release];
    threads_event_signal(target);
  });
}

int gpu_count_uncommitted_in_queue(Gpu *gpu) { return gpu->open_in_queue; }

GpuTimes gpu_times(Gpu *gpu) {
  GpuTimes times = gpu->times;
  if (gpu->thread_since)
    times.thread_seconds[gpu->thread_state] +=
        host_seconds() - gpu->thread_since;
  return times;
}

void gpu_return_freed_memory(Gpu *gpu) {
  // Check first. The check may free resident buffers. They leave their
  // residency sets only at the commit below.
  gpu_check_finished(gpu);
  gpu_commit_residency(gpu);
  objc_autoreleasePoolPop(gpu->pool);
  gpu->pool = objc_autoreleasePoolPush();
}
