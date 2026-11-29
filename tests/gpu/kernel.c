#include "check.h"
#include "gpu/gpu.h"

// Tests running a kernel: the GPU reads what the CPU wrote, the CPU reads what
// the kernel wrote once the work is synced, and buffers are counted in model
// memory while they exist.

static const char library[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void add(device const uint *x [[buffer(0)]], device uint *y "
    "[[buffer(1)]],\n"
    "                constant uint &n [[buffer(2)]]) {\n"
    "  y[0] = x[0] + n;\n"
    "}\n"
    "kernel void fill(device uint *y [[buffer(0)]], uint gid "
    "[[threadgroup_position_in_grid]]) {\n"
    "  y[gid] = gid + 10u;\n"
    "}\n";

int main(void) {
  Memory *memory = memory_new();
  memory_set_limit(memory, 1ull << 30);
  Gpu *gpu = gpu_new(library, sizeof library - 1);
  int add = gpu_find_kernel(gpu, "add");
  check(gpu_find_kernel(gpu, "add") == add,
        "a kernel asked for twice keeps its number");

  uint64_t before = memory_usage(memory).allocated;
  Buf x = gpu_alloc(gpu, memory_shared(memory), 4),
      y = gpu_alloc(gpu, memory_shared(memory), 4);
  check(memory_usage(memory).allocated == before + 2 * gpu_round_up_to_pages(4),
        "each buffer is counted as whole pages");

  ((uint32_t *)x.ptr)[0] = 41;
  uint32_t n = 1;
  GpuCommandBuffer c = gpu_begin(gpu);
  gpu_select_kernel(&c, add);
  gpu_bind_buffer(&c, 0, &x, 0);
  gpu_bind_buffer(&c, 1, &y, 0);
  gpu_copy_bytes(&c, 2, &n, sizeof n);
  gpu_run_kernel(&c, 1, 1, 1, 1, 1, 1);
  gpu_commit(&c);
  gpu_sync(gpu);
  check(((uint32_t *)y.ptr)[0] == 42,
        "after a sync, the CPU reads what the kernel wrote");

  // Indirect threadgroup dispatch from a GPU buffer at a nonzero byte offset
  // (both zero-group no-op and multi-group execution).
  int fill = gpu_find_kernel(gpu, "fill");
  Buf ind = gpu_alloc(gpu, memory_shared(memory), 6 * sizeof(uint32_t));
  Buf out = gpu_alloc(gpu, memory_shared(memory), 4 * sizeof(uint32_t));
  uint32_t *indp = ind.ptr, *outp = out.ptr;
  indp[0] = 0, indp[1] = 1, indp[2] = 1;
  indp[3] = 4, indp[4] = 1, indp[5] = 1;
  outp[0] = outp[1] = outp[2] = outp[3] = 99;
  c = gpu_begin(gpu);
  gpu_select_kernel(&c, fill);
  gpu_bind_buffer(&c, 0, &out, 0);
  gpu_run_kernel_indirect(&c, &ind, 0, 1, 1, 1);
  gpu_commit(&c);
  gpu_sync(gpu);
  check(outp[0] == 99 && outp[3] == 99,
        "indirect dispatch with zero groups leaves output untouched");
  c = gpu_begin(gpu);
  gpu_select_kernel(&c, fill);
  gpu_bind_buffer(&c, 0, &out, 0);
  gpu_run_kernel_indirect(&c, &ind, 3 * sizeof(uint32_t), 1, 1, 1);
  gpu_commit(&c);
  gpu_sync(gpu);
  check(outp[0] == 10 && outp[1] == 11 && outp[2] == 12 && outp[3] == 13,
        "indirect dispatch runs the grid read from the indirect buffer");
  gpu_free(&ind), gpu_free(&out);

  check(gpu_recommended_working_set(gpu) > 0, "the GPU has a working set");
  uint64_t counted = memory_usage(memory).allocated;
  Buf too_big =
      gpu_try_alloc(gpu, memory_shared(memory), 2ull << 30, MEMORY_REQUIRED);
  check(!too_big.obj && memory_usage(memory).allocated == counted,
        "a buffer past the limit is refused, and nothing is counted");
  Buf required = gpu_try_alloc_required(gpu, memory_shared(memory), 2ull << 30);
  check(!required.obj && memory_usage(memory).allocated == counted,
        "a required buffer past the limit is refused when no freed memory "
        "comes back, and nothing is counted");

  gpu_free(&x), gpu_free(&y);
  check(!x.obj && memory_usage(memory).allocated == before,
        "freed buffers are no longer counted");
  return failures != 0;
}
