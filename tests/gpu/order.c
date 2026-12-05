#include "check.h"
#include "copy.h"
#include "gpu/gpu.h"
#include <string.h>

// Tests the order of command buffers: one opened in the queue runs before
// those opened after it, even when it is committed later, and a detached one
// runs after those committed before it, even ones opened after it. Also a
// delayed free with a detached command buffer, and that encoding into a
// committed command buffer or committing it again ends the program.

static const char library[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void add_one(device uint *y [[buffer(0)]]) { y[0] += 1; }\n"
    "kernel void double_it(device uint *y [[buffer(0)]]) { y[0] *= 2; }\n"
    "kernel void write_val(device uint *out [[buffer(0)]],\n"
    "                      constant uint &v [[buffer(1)]],\n"
    "                      uint i [[thread_position_in_grid]]) {\n"
    "  out[i] = v + i;\n"
    "}\n"
    "kernel void sum_two(device const uint *a [[buffer(0)]],\n"
    "                    device const uint *b [[buffer(1)]],\n"
    "                    device uint *out [[buffer(2)]],\n"
    "                    uint i [[thread_position_in_grid]]) {\n"
    "  out[i] = a[i] + b[i];\n"
    "}\n"
    "kernel void fill_grid(device uint *grid [[buffer(0)]],\n"
    "                      device uint *dst [[buffer(1)]]) {\n"
    "  grid[0] = 4; grid[1] = 1; grid[2] = 1;\n"
    "  dst[0] = 7;\n"
    "}\n"
    "kernel void add_addr(device const ulong *ptr [[buffer(0)]],\n"
    "                     device uint *out [[buffer(1)]],\n"
    "                     uint tg [[threadgroup_position_in_grid]]) {\n"
    "  device const uint *src = (device const uint *)ptr[0];\n"
    "  out[tg] = src[0] + tg;\n"
    "}\n";

// Encodes kernel k on y.
static void run(GpuCommandBuffer *c, int k, const Buf *y) {
  gpu_select_kernel(c, k);
  gpu_bind_buffer(c, 0, y, 0);
  gpu_run_kernel(c, 1, 1, 1, 1, 1, 1);
}

// Runs one case that must end the program; the copy returns if it does not.
static void end_case(const char *how) {
  Gpu *gpu = gpu_new(library, sizeof library - 1);
  GpuCommandBuffer c = gpu_begin(gpu);
  gpu_commit(&c);
  if (!strcmp(how, "--encode-committed")) gpu_run_kernel(&c, 1, 1, 1, 1, 1, 1);
  if (!strcmp(how, "--commit-twice")) gpu_commit(&c);
  if (!strcmp(how, "--parallel-unclosed")) {
    GpuCommandBuffer p = gpu_begin_concurrent(gpu);
    gpu_parallel_begin(&p);
    gpu_commit(&p);
  }
  if (!strcmp(how, "--parallel-underflow")) {
    GpuCommandBuffer p = gpu_begin_concurrent(gpu);
    gpu_parallel_end(&p);
  }
}

int main(int argc, char **argv) {
  if (argc == 2) {
    end_case(argv[1]);
    return 0;
  }
  Memory *memory = memory_new();
  MemorySlot *slot = memory_shared(memory);
  Gpu *gpu = gpu_new(library, sizeof library - 1);
  int add_one = gpu_find_kernel(gpu, "add_one"),
      double_it = gpu_find_kernel(gpu, "double_it");
  Buf y = gpu_alloc(gpu, slot, 4);
  uint32_t *value = (uint32_t *)y.ptr;

  *value = 1;
  GpuCommandBuffer first = gpu_begin(gpu), second = gpu_begin(gpu);
  run(&second, add_one, &y);
  gpu_commit(&second);
  run(&first, double_it, &y);
  gpu_commit(&first);
  gpu_sync(gpu);
  check(*value == 3, "a command buffer opened in the queue runs before those "
                     "opened after it, though committed later");

  *value = 1;
  GpuCommandBuffer front = gpu_begin_detached(gpu);
  run(&front, double_it, &y);
  GpuCommandBuffer now = gpu_begin(gpu);
  run(&now, add_one, &y);
  gpu_commit(&now);
  gpu_commit(&front);
  gpu_sync(gpu);
  check(*value == 4, "a detached command buffer runs after those committed "
                     "before it, though opened before them");

  *value = 1;
  GpuCommandBuffer empty = gpu_begin(gpu), behind = gpu_begin(gpu);
  run(&behind, add_one, &y);
  gpu_commit(&behind);
  gpu_commit(&empty);
  gpu_sync(gpu);
  check(*value == 2, "committing a command buffer with nothing encoded lets "
                     "the ones behind it run");

  Buf used = gpu_alloc(gpu, slot, 4);
  uint64_t held = memory_usage(memory).allocated;
  GpuCommandBuffer later = gpu_begin_detached(gpu);
  run(&later, add_one, &used);
  gpu_mark_to_free(&used);
  GpuCommandBuffer other = gpu_begin(gpu);
  run(&other, add_one, &y);
  gpu_commit(&other);
  gpu_sync(gpu);
  int stayed = memory_usage(memory).allocated == held;
  gpu_commit(&later);
  gpu_sync(gpu);
  check(stayed && memory_usage(memory).allocated == held - y.allocated,
        "a buffer that a detached command buffer uses stays counted until it "
        "has finished, though later ones finished first");

  check(ends_with(argv[0], "--encode-committed", "after it was committed"),
        "encoding into a committed command buffer ends the program");
  check(ends_with(argv[0], "--commit-twice", "twice"),
        "committing a command buffer twice ends the program");
  check(ends_with(argv[0], "--parallel-unclosed", "open parallel group"),
        "committing with an open parallel group ends the program");
  check(ends_with(argv[0], "--parallel-underflow", "was not begun"),
        "ending an unopened parallel group ends the program");

  // Concurrent encoder default ordering, parallel groups, indirect + GPU
  // address barriers, signal preservation, and serial no-ops.
  int write_val = gpu_find_kernel(gpu, "write_val"),
      sum_two = gpu_find_kernel(gpu, "sum_two"),
      fill_grid = gpu_find_kernel(gpu, "fill_grid"),
      add_addr = gpu_find_kernel(gpu, "add_addr");
  *value = 1;
  uint32_t expected = 1;
  GpuCommandBuffer cc = gpu_begin_concurrent(gpu);
  for (int i = 0; i < 12; i++) {
    run(&cc, add_one, &y);
    run(&cc, double_it, &y);
    expected = (expected + 1u) * 2u;
  }
  gpu_commit(&cc);
  gpu_sync(gpu);
  check(*value == expected,
        "a concurrent encoder orders sequential dispatches by default");

  const uint32_t n = 1024;
  Buf a = gpu_alloc(gpu, slot, n * sizeof(uint32_t));
  Buf b = gpu_alloc(gpu, slot, n * sizeof(uint32_t));
  Buf out = gpu_alloc(gpu, slot, n * sizeof(uint32_t));
  Buf ind = gpu_alloc(gpu, slot, 3 * sizeof(uint32_t));
  Buf src = gpu_alloc(gpu, slot, sizeof(uint32_t));
  Buf ptr = gpu_alloc(gpu, slot, sizeof(uint64_t));
  Buf ind_out = gpu_alloc(gpu, slot, 4 * sizeof(uint32_t));
  memset(a.ptr, 0, a.size), memset(b.ptr, 0, b.size);
  memset(out.ptr, 0, out.size), memset(ind.ptr, 0, ind.size);
  memset(src.ptr, 0, src.size), memset(ind_out.ptr, 0, ind_out.size);
  gpu_set_resident(&src, 1);
  gpu_commit_residency(gpu);
  *(uint64_t *)ptr.ptr = src.address;

  uint32_t va = 10, vb = 100;
  GpuEvent *ev = gpu_event_new(gpu);
  cc = gpu_begin_concurrent(gpu);
  gpu_parallel_begin(&cc);
  gpu_select_kernel(&cc, write_val);
  gpu_bind_buffer(&cc, 0, &a, 0);
  gpu_copy_bytes(&cc, 1, &va, sizeof va);
  gpu_run_kernel(&cc, n / 64, 1, 1, 64, 1, 1);
  gpu_bind_buffer(&cc, 0, &b, 0);
  gpu_copy_bytes(&cc, 1, &vb, sizeof vb);
  gpu_run_kernel(&cc, n / 64, 1, 1, 64, 1, 1);
  gpu_select_kernel(&cc, fill_grid);
  gpu_bind_buffer(&cc, 0, &ind, 0);
  gpu_bind_buffer(&cc, 1, &src, 0);
  gpu_run_kernel(&cc, 1, 1, 1, 1, 1, 1);
  gpu_barrier(&cc);
  gpu_select_kernel(&cc, sum_two);
  gpu_bind_buffer(&cc, 0, &a, 0);
  gpu_bind_buffer(&cc, 1, &b, 0);
  gpu_bind_buffer(&cc, 2, &out, 0);
  gpu_run_kernel(&cc, n / 64, 1, 1, 64, 1, 1);
  gpu_select_kernel(&cc, add_addr);
  gpu_bind_buffer(&cc, 0, &ptr, 0);
  gpu_bind_buffer(&cc, 1, &ind_out, 0);
  gpu_run_kernel_indirect(&cc, &ind, 0, 1, 1, 1);
  gpu_parallel_end(&cc);
  uint64_t sig = gpu_signal(&cc, ev);
  int stayed_concurrent = cc.concurrent == 1;
  *value = 5;
  run(&cc, double_it, &y);
  run(&cc, add_one, &y);
  gpu_commit(&cc);
  gpu_sync(gpu);

  int sum_ok = 1;
  for (uint32_t i = 0; i < n && sum_ok; i++)
    sum_ok = ((uint32_t *)out.ptr)[i] == va + vb + 2u * i;
  int ind_ok = 1;
  for (uint32_t i = 0; i < 4 && ind_ok; i++)
    ind_ok = ((uint32_t *)ind_out.ptr)[i] == 7u + i;
  check(sum_ok, "gpu_barrier orders parallel writes before later reads");
  check(ind_ok, "gpu_barrier orders indirect dispatch args and GPU addresses");
  check(sig == 1 && stayed_concurrent && *value == 11,
        "gpu_signal preserves concurrent mode and orders later dispatches");

  *value = 3;
  GpuCommandBuffer ser = gpu_begin(gpu);
  gpu_parallel_begin(&ser);
  run(&ser, add_one, &y);
  gpu_barrier(&ser);
  run(&ser, double_it, &y);
  gpu_parallel_end(&ser);
  gpu_commit(&ser);
  gpu_sync(gpu);
  check(*value == 8, "parallel helpers and barriers work cleanly on serial "
                     "command buffers");

  gpu_event_free(ev);
  gpu_free(&a), gpu_free(&b), gpu_free(&out), gpu_free(&ind), gpu_free(&src),
      gpu_free(&ptr), gpu_free(&ind_out);
  return failures != 0;
}
