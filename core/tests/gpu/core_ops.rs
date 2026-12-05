//! Metal GPU runtime and AVFoundation video integration tests.
//!
//! Ports the 12 core runtime tests from `tests/gpu/`: `address`, `times`,
//! `clock`, `thread_states`, `signal`, `kernel`, `mark_to_free`, `eviction`,
//! `finished`, `residency`, `order`, and `video`.

use core::f64::consts::TAU;
use core::ffi::{CStr, c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::{AtomicI32, Ordering};
use std::process::{Command, Output};
use std::time::Duration;

use eremite_core::base::{monotonic_seconds, shutdown_request};
use eremite_core::engine::kv_pages::{
    KvPageTable, kv_page_backend_gpu, kv_page_layout_init, kv_page_table_free, kv_page_table_init,
    kv_page_table_prepare_write,
};
use eremite_core::engine::resample::image_resize_rgb_lanczos;
use eremite_core::engine::state_growth::StateGrowthPolicy;
use eremite_core::gpu::{
    Buf, GPU_THREAD_STATES, Gpu, GpuCommandBuffer, gpu_alloc, gpu_barrier, gpu_begin,
    gpu_begin_concurrent, gpu_begin_detached, gpu_bind_buffer, gpu_check_finished,
    gpu_clock_keeper_new, gpu_commit, gpu_commit_residency, gpu_copy_bytes,
    gpu_count_uncommitted_in_queue, gpu_declare_read, gpu_event_free, gpu_event_new,
    gpu_event_notify, gpu_find_kernel, gpu_free, gpu_has_finished, gpu_has_signaled,
    gpu_keep_clock_up, gpu_mark_to_free, gpu_new, gpu_notify_finished, gpu_parallel_begin,
    gpu_parallel_end, gpu_recommended_working_set, gpu_residency, gpu_return_freed_memory,
    gpu_round_up_to_pages, gpu_run_kernel, gpu_run_kernel_indirect, gpu_select_kernel,
    gpu_set_residency_set_bytes, gpu_set_resident, gpu_set_signal_timeout, gpu_set_thread_state,
    gpu_signal, gpu_sync, gpu_times, gpu_try_alloc, gpu_try_alloc_required,
    gpu_wait_for_clock_keeper, gpu_wait_signal, gpu_wait_until_finished,
};
use eremite_core::memory::{
    MemoryAccount, MemoryAdmission, MemoryKind, MemorySlot, memory_account_init, memory_free,
    memory_new, memory_set_eviction_callback, memory_set_limit, memory_shared, memory_slot_init,
    memory_slot_remove, memory_usage,
};
use eremite_core::platform::threads::{
    threads_event_free, threads_event_new, threads_event_take, threads_event_wait,
};
use eremite_core::video::{
    VIDEO_AUDIO_CHANNELS, VIDEO_ENCODE_DEFAULT_TIMEOUT_S, VIDEO_RGB_CHANNELS, VideoDecodeOptions,
    VideoDecoded, audio_decode_pcm_mono, audio_decode_pcm_with_timeout, video_decode_mp4_bounded,
    video_decoded_free, video_encode_mp4_with_timeout,
};

/// Environment variable selecting an isolated child subcase inside a re-exec'd test.
const SUBCASE_ENV: &str = "EREMITE_GPU_SUBCASE";

/// Default GPU signal wait timeout in seconds used by `core/objc/metal.m`.
const DEFAULT_SIGNAL_TIMEOUT_S: f64 = 60.0;

unsafe extern "C" {
    /// Returns the actual heap block size allocated by macOS `malloc` for `ptr`.
    fn malloc_size(ptr: *const c_void) -> usize;
}

/// Compiles inline Metal shader source text on the default GPU device.
unsafe fn compile_gpu(source: &str) -> *mut Gpu {
    // SAFETY: `source` holds `source.len()` readable UTF-8 bytes during compilation.
    unsafe { gpu_new(source.as_ptr().cast::<c_char>(), source.len()) }
}

/// Re-execs the current test binary on one exact ignored test with `SUBCASE_ENV` set.
fn spawn_subcase(test_name: &str, subcase: &str) -> Output {
    let exe = std::env::current_exe().expect("locate current test executable");
    Command::new(exe)
        .args(["--exact", test_name, "--ignored", "--nocapture"])
        .env(SUBCASE_ENV, subcase)
        .output()
        .expect("spawn isolated GPU test subprocess")
}

/// Asserts that `subcase` exits with a non-zero status and emits `expected` on stdout or stderr.
fn assert_dies_with(test_name: &str, subcase: &str, expected: &str, message: &str) {
    let output = spawn_subcase(test_name, subcase);
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    combined.push_str(&String::from_utf8_lossy(&output.stderr));
    let exited_nonzero = output.status.code().is_some_and(|code| code != 0);
    assert!(
        exited_nonzero && combined.contains(expected),
        "{message} (status={:?}, expected substring={expected:?}, output={combined:?})",
        output.status.code(),
    );
}

/// Reads the first `u32` from a host-visible Metal buffer.
unsafe fn read_u32_at(buf: &Buf, index: usize) -> u32 {
    // SAFETY: Caller ensures `buf.ptr` is mapped and holds at least `index + 1` `u32` values.
    unsafe { *buf.ptr.cast::<u32>().add(index) }
}

/// Writes a `u32` element into a host-visible Metal buffer.
unsafe fn write_u32_at(buf: &Buf, index: usize, value: u32) {
    // SAFETY: Caller ensures `buf.ptr` is mapped, writable, and holds at least `index + 1` `u32` values.
    unsafe { *buf.ptr.cast::<u32>().add(index) = value };
}

/// Converts a nullable static C error string pointer into a Rust string.
unsafe fn c_err_string(err: *const c_char) -> String {
    if err.is_null() {
        String::new()
    } else {
        // SAFETY: Shim writes static NUL-terminated ASCII messages.
        unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Tests reaching a buffer through its GPU virtual address declared as read-only.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_address() {
    /// Metal shader reading an element through a device pointer stored in a table buffer.
    const LIBRARY: &str = concat!(
        "#include <metal_stdlib>\n",
        "using namespace metal;\n",
        "struct Ref {\n",
        "  device const uint *x;\n",
        "};\n",
        "kernel void through(device const Ref *refs [[buffer(0)]],\n",
        "                    device uint *y [[buffer(1)]]) {\n",
        "  y[0] = refs[0].x[0];\n",
        "}\n",
    );
    /// Distinct sentinel value written to `x` and read through `table`.
    const SENTINEL: u32 = 123_456_789;

    // SAFETY: All GPU and memory handles are created and freed in valid order.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_gpu(LIBRARY);
        let through = gpu_find_kernel(gpu, c"through".as_ptr());
        let mut x = gpu_alloc(gpu, slot, 4);
        let mut table = gpu_alloc(gpu, slot, 8);
        let mut y = gpu_alloc(gpu, slot, 4);
        assert!(
            x.address != 0 && x.address != table.address,
            "each buffer has its own GPU address"
        );
        write_u32_at(&x, 0, SENTINEL);
        *table.ptr.cast::<u64>() = x.address;
        let mut c = gpu_begin(gpu);
        gpu_select_kernel(&raw mut c, through);
        gpu_bind_buffer(&raw mut c, 0, &raw const table, 0);
        gpu_bind_buffer(&raw mut c, 1, &raw const y, 0);
        gpu_declare_read(&raw mut c, &raw const x);
        gpu_run_kernel(&raw mut c, 1, 1, 1, 1, 1, 1);
        gpu_commit(&raw mut c);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&y, 0),
            SENTINEL,
            "a kernel reads a used buffer through its address"
        );
        gpu_free(&raw mut x);
        gpu_free(&raw mut table);
        gpu_free(&raw mut y);
        memory_free(memory);
    }
}

/// Commits one command buffer running a single-buffer kernel and returns its sequence number.
unsafe fn commit_single_buffer(gpu: *mut Gpu, kernel: c_int, y: &Buf) -> u64 {
    // SAFETY: Caller passes a live `gpu`, compiled `kernel`, and live buffer `y`.
    unsafe {
        let mut c = gpu_begin(gpu);
        gpu_select_kernel(&raw mut c, kernel);
        gpu_bind_buffer(&raw mut c, 0, y, 0);
        gpu_run_kernel(&raw mut c, 1, 1, 1, 1, 1, 1);
        gpu_commit(&raw mut c);
        c.number
    }
}

/// Tests GPU busy time, idle time across a 20 ms gap, and exclusion of gaps across `gpu_sync`.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_times_accounting() {
    /// Minimal Metal kernel touching one `uint` element.
    const LIBRARY: &str = "kernel void nothing(device uint *y [[buffer(0)]]) { y[0] = 1; }\n";
    /// Sleep gap between two committed command buffers in microseconds (20 ms).
    const GAP_US: u64 = 20_000;

    // SAFETY: All GPU and memory handles stay valid until after `gpu_sync`.
    unsafe {
        let memory = memory_new();
        let gpu = compile_gpu(LIBRARY);
        let nothing = gpu_find_kernel(gpu, c"nothing".as_ptr());
        let mut y = gpu_alloc(gpu, memory_shared(memory), 4);

        let _ = commit_single_buffer(gpu, nothing, &y);
        gpu_sync(gpu);
        let _ = commit_single_buffer(gpu, nothing, &y);
        std::thread::sleep(Duration::from_micros(GAP_US));
        let _ = commit_single_buffer(gpu, nothing, &y);
        gpu_sync(gpu);
        let times = gpu_times(gpu);
        assert!(times.busy_seconds > 0.0, "the GPU's busy time is counted");
        assert!(
            times.idle_seconds > (GAP_US as f64) * 0.5e-6,
            "an idle time of about 20 ms between two command buffers is counted"
        );

        let _ = commit_single_buffer(gpu, nothing, &y);
        gpu_sync(gpu);
        let after = gpu_times(gpu);
        assert!(
            after.idle_seconds == times.idle_seconds && after.busy_seconds > times.busy_seconds,
            "the time across a gpu_sync is not counted as idle"
        );
        gpu_free(&raw mut y);
        memory_free(memory);
    }
}

/// Tests keeping the GPU clock up: buffer accounting, spin duration, concurrency, and non-blocking open queue.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_clock() {
    /// Empty Metal kernel used to run main-queue work alongside a clock-keeper spin.
    const LIBRARY: &str = "kernel void nothing() {}\n";
    /// Target spin duration for median timing check in seconds (20 ms).
    const SPIN_SECONDS: f64 = 0.02;
    /// Warm-up spins letting the GPU clock settle before timing.
    const SETTLE: usize = 15;
    /// Timed spins used to take the median duration.
    const TIMED: usize = 5;
    /// Long spin duration in seconds used to verify main-queue work overlaps it.
    const LONG_SPIN_SECONDS: f64 = 0.1;

    // SAFETY: `memory`, `gpu`, and `keeper` remain live for the duration of the test.
    unsafe {
        let memory = memory_new();
        let gpu = compile_gpu(LIBRARY);
        let before = memory_usage(memory).allocated;
        let keeper = gpu_clock_keeper_new(gpu, memory_shared(memory));
        assert_eq!(
            memory_usage(memory).allocated,
            before + gpu_round_up_to_pages(size_of::<f32>()) as u64,
            "the clock keeper's buffer is counted in its slot"
        );

        let mut samples = [0.0_f64; TIMED];
        for i in 0..(SETTLE + TIMED) {
            let start = monotonic_seconds();
            gpu_keep_clock_up(keeper, SPIN_SECONDS);
            gpu_wait_for_clock_keeper(keeper);
            if i >= SETTLE {
                samples[i - SETTLE] = monotonic_seconds() - start;
            }
        }
        samples.sort_by(f64::total_cmp);
        let median = samples[TIMED / 2];
        println!(
            "a spin of 20 ms took {:.1} ms, the median of 5",
            median * 1e3
        );
        assert!(
            (SPIN_SECONDS * 0.75..=SPIN_SECONDS * 1.5).contains(&median),
            "a spin of 20 ms takes between 15 and 30 ms (got {median:.6} s)"
        );

        let nothing = gpu_find_kernel(gpu, c"nothing".as_ptr());
        let start = monotonic_seconds();
        gpu_keep_clock_up(keeper, LONG_SPIN_SECONDS);
        let mut beside = gpu_begin(gpu);
        gpu_select_kernel(&raw mut beside, nothing);
        gpu_run_kernel(&raw mut beside, 1, 1, 1, 1, 1, 1);
        gpu_commit(&raw mut beside);
        gpu_sync(gpu);
        let done = monotonic_seconds() - start;
        gpu_wait_for_clock_keeper(keeper);
        println!(
            "work committed during a spin of 100 ms was done after {:.1} ms",
            done * 1e3
        );
        assert!(
            done < LONG_SPIN_SECONDS / 2.0,
            "work on the main queue runs beside a spin"
        );

        let mut open = gpu_begin(gpu);
        let open_start = monotonic_seconds();
        gpu_keep_clock_up(keeper, SPIN_SECONDS);
        gpu_wait_for_clock_keeper(keeper);
        assert!(
            monotonic_seconds() - open_start < SPIN_SECONDS * 1.5,
            "a command buffer open in the main queue does not hold a spin back"
        );
        gpu_commit(&raw mut open);
        gpu_sync(gpu);
    }
}

/// Tests GPU idle time attribution by committing-thread state and out-of-range state rejection.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_thread_states() {
    /// Minimal Metal kernel writing one `uint` element.
    const LIBRARY: &str = "kernel void nothing(device uint *y [[buffer(0)]]) { y[0] = 1; }\n";
    /// Thread state active before the idle gap.
    const BEFORE: c_int = 1;
    /// Thread state active during the idle gap.
    const IDLE: c_int = 2;
    /// Thread state active after the idle gap.
    const AFTER: c_int = 3;
    /// Idle gap duration in microseconds (20 ms).
    const GAP_US: u64 = 20_000;

    if let Ok(subcase) = std::env::var(SUBCASE_ENV) {
        if subcase == "out_of_range" {
            // SAFETY: Isolated child process expected to terminate inside `gpu_set_thread_state`.
            unsafe {
                let gpu = compile_gpu(LIBRARY);
                gpu_set_thread_state(gpu, GPU_THREAD_STATES as c_int);
            }
        }
        return;
    }

    // SAFETY: All GPU and memory handles stay valid until freed after completion.
    unsafe {
        let memory = memory_new();
        let gpu = compile_gpu(LIBRARY);
        let nothing = gpu_find_kernel(gpu, c"nothing".as_ptr());
        let mut y = gpu_alloc(gpu, memory_shared(memory), 4);

        let _ = commit_single_buffer(gpu, nothing, &y);
        gpu_sync(gpu);

        gpu_set_thread_state(gpu, BEFORE);
        let first = commit_single_buffer(gpu, nothing, &y);
        gpu_wait_until_finished(gpu, first);
        gpu_check_finished(gpu);
        gpu_set_thread_state(gpu, IDLE);
        std::thread::sleep(Duration::from_micros(GAP_US));
        gpu_set_thread_state(gpu, AFTER);
        let second = commit_single_buffer(gpu, nothing, &y);
        gpu_wait_until_finished(gpu, second);
        gpu_check_finished(gpu);

        let times = gpu_times(gpu);
        let split: f64 = times.idle_by_state.iter().sum();
        let idle_idx = IDLE as usize;
        println!(
            "idle {:.2} ms, {:.2} ms of it in the idle state; the thread spent {:.2} ms in that state",
            times.idle_seconds * 1e3,
            times.idle_by_state[idle_idx] * 1e3,
            times.thread_seconds[idle_idx] * 1e3,
        );
        assert!(
            times.idle_by_state[idle_idx] > (GAP_US as f64) * 0.9e-6
                && times.idle_by_state[idle_idx] <= times.idle_seconds,
            "the GPU's idle time while the thread waited counts for that state"
        );
        assert!(
            split <= times.idle_seconds * 1.000_001 && split > times.idle_seconds * 0.9,
            "the idle time is split over the thread's states"
        );
        assert!(
            times.thread_seconds[idle_idx] >= (GAP_US as f64) * 1e-6
                && times.thread_seconds[BEFORE as usize] > 0.0
                && times.thread_seconds[AFTER as usize] > 0.0,
            "the thread's seconds in each state are counted"
        );
        gpu_free(&raw mut y);
        memory_free(memory);
    }

    assert_dies_with(
        "core_ops::gpu_thread_states",
        "out_of_range",
        "out of range",
        "a thread state out of range ends the program",
    );
}

/// Encodes `y[0] = x[0] + 1` using the compiled `add` kernel.
unsafe fn encode_add_one(c: *mut GpuCommandBuffer, add: c_int, x: &Buf, y: &Buf) {
    let one: u32 = 1;
    // SAFETY: Caller supplies an active command buffer, valid `add` kernel, and live buffers.
    unsafe {
        gpu_select_kernel(c, add);
        gpu_bind_buffer(c, 0, x, 0);
        gpu_bind_buffer(c, 1, y, 0);
        gpu_copy_bytes(c, 2, (&raw const one).cast::<c_void>(), size_of::<u32>());
        gpu_run_kernel(c, 1, 1, 1, 1, 1, 1);
    }
}

/// Tests GPU shared event signals, waits, and fatal error cases in isolated subprocesses.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_signal_and_wait() {
    /// Metal shader adding a constant `uint` scalar to `x[0]`.
    const LIBRARY: &str = concat!(
        "#include <metal_stdlib>\n",
        "using namespace metal;\n",
        "kernel void add(device const uint *x [[buffer(0)]],\n",
        "                device uint *y [[buffer(1)]],\n",
        "                constant uint &n [[buffer(2)]]) {\n",
        "  y[0] = x[0] + n;\n",
        "}\n",
    );
    /// Short timeout used in the uncommitted-signal failure subcase.
    const SHORT_TIMEOUT_S: f64 = 0.5;

    if let Ok(subcase) = std::env::var(SUBCASE_ENV) {
        // SAFETY: Isolated child process exercising fatal GPU signal checks.
        unsafe {
            let gpu = compile_gpu(LIBRARY);
            let event = gpu_event_new(gpu);
            match subcase.as_str() {
                "never_given" => gpu_wait_signal(event, 1),
                "never_committed" => {
                    let mut c = gpu_begin(gpu);
                    let value = gpu_signal(&raw mut c, event);
                    gpu_set_signal_timeout(gpu, SHORT_TIMEOUT_S);
                    gpu_wait_signal(event, value);
                    gpu_set_signal_timeout(gpu, DEFAULT_SIGNAL_TIMEOUT_S);
                }
                "another_gpu" => {
                    let other = compile_gpu(LIBRARY);
                    let mut c = gpu_begin(other);
                    let _ = gpu_signal(&raw mut c, event);
                }
                _ => {}
            }
        }
        return;
    }

    // SAFETY: All GPU, event, and buffer handles stay live across execution and sync.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_gpu(LIBRARY);
        let event = gpu_event_new(gpu);
        let add = gpu_find_kernel(gpu, c"add".as_ptr());
        let mut x = gpu_alloc(gpu, slot, 4);
        let mut y = gpu_alloc(gpu, slot, 4);
        let mut z = gpu_alloc(gpu, slot, 4);
        write_u32_at(&x, 0, 41);

        let mut c = gpu_begin(gpu);
        encode_add_one(&raw mut c, add, &x, &y);
        let value = gpu_signal(&raw mut c, event);
        encode_add_one(&raw mut c, add, &y, &z);
        gpu_commit(&raw mut c);
        gpu_wait_signal(event, value);
        assert!(
            value == 1 && read_u32_at(&y, 0) == 42,
            "after a wait for a signal, the CPU reads what the GPU wrote before it"
        );
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&z, 0),
            43,
            "the work after a signal runs in the same command buffer"
        );
        gpu_event_free(event);
        gpu_free(&raw mut x);
        gpu_free(&raw mut y);
        gpu_free(&raw mut z);
        memory_free(memory);
    }

    assert_dies_with(
        "core_ops::gpu_signal_and_wait",
        "never_given",
        "never gave out",
        "a wait for a value the event never gave out ends the program without waiting",
    );
    assert_dies_with(
        "core_ops::gpu_signal_and_wait",
        "never_committed",
        "not signaled in 0.5 s",
        "a wait for a signal that does not come ends the program after the timeout",
    );
    assert_dies_with(
        "core_ops::gpu_signal_and_wait",
        "another_gpu",
        "another GPU",
        "a signal on an event of another GPU ends the program",
    );
}

/// Tests kernel caching, direct and indirect dispatch, working-set query, and allocation limits.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_kernel() {
    /// Metal library with scalar `add` and threadgroup-indexed `fill` kernels.
    const LIBRARY: &str = concat!(
        "#include <metal_stdlib>\n",
        "using namespace metal;\n",
        "kernel void add(device const uint *x [[buffer(0)]], device uint *y [[buffer(1)]],\n",
        "                constant uint &n [[buffer(2)]]) {\n",
        "  y[0] = x[0] + n;\n",
        "}\n",
        "kernel void fill(device uint *y [[buffer(0)]], uint gid [[threadgroup_position_in_grid]]) {\n",
        "  y[gid] = gid + 10u;\n",
        "}\n",
    );
    /// Global memory cap (1 GiB) used to test over-limit refusal.
    const LIMIT_BYTES: u64 = 1u64 << 30;
    /// Allocation size exceeding `LIMIT_BYTES` (2 GiB).
    const OVER_LIMIT_BYTES: usize = 2usize << 30;

    // SAFETY: All GPU and memory handles stay valid until freed after sync.
    unsafe {
        let memory = memory_new();
        memory_set_limit(memory, LIMIT_BYTES);
        let slot = memory_shared(memory);
        let gpu = compile_gpu(LIBRARY);
        let add = gpu_find_kernel(gpu, c"add".as_ptr());
        assert_eq!(
            gpu_find_kernel(gpu, c"add".as_ptr()),
            add,
            "a kernel asked for twice keeps its number"
        );

        let before = memory_usage(memory).allocated;
        let mut x = gpu_alloc(gpu, slot, 4);
        let mut y = gpu_alloc(gpu, slot, 4);
        assert_eq!(
            memory_usage(memory).allocated,
            before + 2 * gpu_round_up_to_pages(4) as u64,
            "each buffer is counted as whole pages"
        );

        write_u32_at(&x, 0, 41);
        let n: u32 = 1;
        let mut c = gpu_begin(gpu);
        gpu_select_kernel(&raw mut c, add);
        gpu_bind_buffer(&raw mut c, 0, &raw const x, 0);
        gpu_bind_buffer(&raw mut c, 1, &raw const y, 0);
        gpu_copy_bytes(
            &raw mut c,
            2,
            (&raw const n).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(&raw mut c, 1, 1, 1, 1, 1, 1);
        gpu_commit(&raw mut c);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&y, 0),
            42,
            "after a sync, the CPU reads what the kernel wrote"
        );

        let fill = gpu_find_kernel(gpu, c"fill".as_ptr());
        let mut ind = gpu_alloc(gpu, slot, 6 * size_of::<u32>());
        let mut out = gpu_alloc(gpu, slot, 4 * size_of::<u32>());
        let ind_slice = core::slice::from_raw_parts_mut(ind.ptr.cast::<u32>(), 6);
        ind_slice.copy_from_slice(&[0, 1, 1, 4, 1, 1]);
        let out_slice = core::slice::from_raw_parts_mut(out.ptr.cast::<u32>(), 4);
        out_slice.fill(99);

        c = gpu_begin(gpu);
        gpu_select_kernel(&raw mut c, fill);
        gpu_bind_buffer(&raw mut c, 0, &raw const out, 0);
        gpu_run_kernel_indirect(&raw mut c, &raw const ind, 0, 1, 1, 1);
        gpu_commit(&raw mut c);
        gpu_sync(gpu);
        assert!(
            read_u32_at(&out, 0) == 99 && read_u32_at(&out, 3) == 99,
            "indirect dispatch with zero groups leaves output untouched"
        );

        c = gpu_begin(gpu);
        gpu_select_kernel(&raw mut c, fill);
        gpu_bind_buffer(&raw mut c, 0, &raw const out, 0);
        gpu_run_kernel_indirect(&raw mut c, &raw const ind, 3 * size_of::<u32>(), 1, 1, 1);
        gpu_commit(&raw mut c);
        gpu_sync(gpu);
        assert_eq!(
            core::slice::from_raw_parts(out.ptr.cast::<u32>(), 4),
            &[10, 11, 12, 13],
            "indirect dispatch runs the grid read from the indirect buffer"
        );
        gpu_free(&raw mut ind);
        gpu_free(&raw mut out);

        assert!(
            gpu_recommended_working_set(gpu) > 0,
            "the GPU has a working set"
        );
        let counted = memory_usage(memory).allocated;
        let too_big = gpu_try_alloc(gpu, slot, OVER_LIMIT_BYTES, MemoryAdmission::Required);
        assert!(
            too_big.obj.is_null() && memory_usage(memory).allocated == counted,
            "a buffer past the limit is refused, and nothing is counted"
        );
        let required = gpu_try_alloc_required(gpu, slot, OVER_LIMIT_BYTES);
        assert!(
            required.obj.is_null() && memory_usage(memory).allocated == counted,
            "a required buffer past the limit is refused when no freed memory comes back, and nothing is counted"
        );

        gpu_free(&raw mut x);
        gpu_free(&raw mut y);
        assert!(
            x.obj.is_null() && memory_usage(memory).allocated == before,
            "freed buffers are no longer counted"
        );
        memory_free(memory);
    }
}

/// Encodes a single-thread single-buffer kernel `kernel` on `y`.
unsafe fn encode_unary(c: *mut GpuCommandBuffer, kernel: c_int, y: &Buf) {
    // SAFETY: Caller supplies an active command buffer, valid `kernel`, and live `y`.
    unsafe {
        gpu_select_kernel(c, kernel);
        gpu_bind_buffer(c, 0, y, 0);
        gpu_run_kernel(c, 1, 1, 1, 1, 1, 1);
    }
}

/// Tests immediate and deferred buffer release via `gpu_mark_to_free` and residency cleanup.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_mark_to_free_deferred() {
    /// Metal shader incrementing `y[0]` by 1.
    const LIBRARY: &str = concat!(
        "#include <metal_stdlib>\n",
        "using namespace metal;\n",
        "kernel void add_one(device uint *y [[buffer(0)]]) { y[0] += 1; }\n",
    );

    // SAFETY: All GPU and memory handles stay valid until after final `gpu_sync`.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_gpu(LIBRARY);
        let add_one = gpu_find_kernel(gpu, c"add_one".as_ptr());
        let page = gpu_round_up_to_pages(4) as u64;

        let mut idle = gpu_alloc(gpu, slot, 4);
        let mut held = memory_usage(memory).allocated;
        gpu_mark_to_free(&raw mut idle);
        assert!(
            idle.obj.is_null() && memory_usage(memory).allocated == held - page,
            "when no GPU work is unfinished, the buffer is freed at once"
        );

        let mut used = gpu_alloc(gpu, slot, 4);
        gpu_set_resident(&raw const used, 1);
        gpu_commit_residency(gpu);
        held = memory_usage(memory).allocated;
        let mut ahead = gpu_begin(gpu);
        let mut c = gpu_begin(gpu);
        encode_unary(&raw mut c, add_one, &used);
        gpu_commit(&raw mut c);
        gpu_mark_to_free(&raw mut used);
        assert!(
            used.obj.is_null() && memory_usage(memory).allocated == held,
            "while GPU work that may use the buffer is unfinished, it stays counted"
        );
        gpu_check_finished(gpu);
        assert_eq!(
            memory_usage(memory).allocated,
            held,
            "gpu_check_finished does not free it while that work is unfinished"
        );
        gpu_commit(&raw mut ahead);
        while memory_usage(memory).allocated == held {
            gpu_check_finished(gpu);
        }
        assert_eq!(
            memory_usage(memory).allocated,
            held - page,
            "once that work has finished, gpu_check_finished frees it, with no gpu_sync"
        );
        let r = gpu_residency(gpu);
        assert!(
            r.buffers == 0 && r.bytes == 0,
            "deferred gpu_mark_to_free commits residency removal once freed"
        );

        let mut encoding = gpu_alloc(gpu, slot, 4);
        held = memory_usage(memory).allocated;
        let mut d = gpu_begin(gpu);
        encode_unary(&raw mut d, add_one, &encoding);
        gpu_mark_to_free(&raw mut encoding);
        let stayed = memory_usage(memory).allocated == held;
        gpu_commit(&raw mut d);
        gpu_sync(gpu);
        assert!(
            stayed && memory_usage(memory).allocated == held - page,
            "a command buffer still being encoded also keeps the buffer until it has finished"
        );

        let mut early = gpu_alloc(gpu, slot, 4);
        let mut out = gpu_alloc(gpu, slot, 4);
        held = memory_usage(memory).allocated;
        let mut e = gpu_begin(gpu);
        encode_unary(&raw mut e, add_one, &early);
        gpu_commit(&raw mut e);
        gpu_mark_to_free(&raw mut early);
        let mut later = gpu_begin(gpu);
        gpu_sync(gpu);
        assert_eq!(
            memory_usage(memory).allocated,
            held - page,
            "a command buffer begun after the call does not keep the buffer"
        );
        encode_unary(&raw mut later, add_one, &out);
        gpu_commit(&raw mut later);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&out, 0),
            1,
            "gpu_sync does not break a command buffer that is still being encoded"
        );
        gpu_free(&raw mut out);
        memory_free(memory);
    }
}

/// Evictable synthetic expert entry used by `gpu_eviction`.
#[repr(C)]
struct EvictionExpert {
    /// Accounting slot holding `buf`.
    slot: MemorySlot,
    /// Resident GPU buffer freed when `evict_expert` runs.
    buf: Buf,
    /// Number of times `evict_expert` has been invoked.
    evicted: c_int,
}

/// Eviction callback freeing the expert's GPU buffer and incrementing its eviction count.
unsafe extern "C" fn evict_expert(context: *mut c_void) {
    // SAFETY: `context` points to the heap-pinned `EvictionExpert` registered with `memory_slot_init`.
    unsafe {
        let expert = context.cast::<EvictionExpert>();
        gpu_free(&raw mut (*expert).buf);
        (*expert).evicted += 1;
    }
}

/// Post-eviction callback returning deferred GPU buffers and committing residency removals.
unsafe extern "C" fn after_evictions(gpu: *mut c_void) {
    // SAFETY: `gpu` is the live `Gpu` handle passed to `memory_set_eviction_callback`.
    unsafe { gpu_return_freed_memory(gpu.cast::<Gpu>()) };
}

/// Tests eviction during unfinished command buffers and `gpu_return_freed_memory` residency cleanup.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_eviction() {
    /// Metal shader incrementing `y[0]` by 1.
    const LIBRARY: &str = concat!(
        "#include <metal_stdlib>\n",
        "using namespace metal;\n",
        "kernel void add_one(device uint *y [[buffer(0)]]) { y[0] += 1; }\n",
    );
    /// Total memory limit forcing eviction of the idle expert (64 MiB).
    const LIMIT: u64 = 64u64 << 20;
    /// Idle expert buffer size occupying most of `LIMIT` (56 MiB).
    const EXPERT_BYTES: usize = 56usize << 20;
    /// Subsequent allocation forcing the expert out (16 MiB).
    const MORE_BYTES: usize = 16usize << 20;

    // SAFETY: `cache` and `expert` stay pinned on the heap until `memory_free` completes.
    unsafe {
        let memory = memory_new();
        memory_set_limit(memory, LIMIT);
        let shared = memory_shared(memory);
        let gpu = compile_gpu(LIBRARY);
        memory_set_eviction_callback(memory, Some(after_evictions), gpu.cast::<c_void>());
        let add_one = gpu_find_kernel(gpu, c"add_one".as_ptr());

        let mut cache = Box::new(MemoryAccount::default());
        memory_account_init(memory, &raw mut *cache, c"expert cache".as_ptr(), 0);
        let mut expert = Box::new(EvictionExpert {
            slot: MemorySlot::default(),
            buf: Buf::default(),
            evicted: 0,
        });
        let expert_ptr: *mut EvictionExpert = &raw mut *expert;
        memory_slot_init(
            &raw mut (*expert_ptr).slot,
            &raw mut *cache,
            MemoryKind::Model,
            ptr::null_mut(),
            c"routed expert".as_ptr(),
            Some(evict_expert),
            expert_ptr.cast::<c_void>(),
        );
        (*expert_ptr).buf = gpu_alloc(gpu, &raw mut (*expert_ptr).slot, EXPERT_BYTES);
        gpu_set_resident(&raw const (*expert_ptr).buf, 1);
        gpu_commit_residency(gpu);
        let mut out = gpu_alloc(gpu, shared, 4);

        let mut ahead = gpu_begin(gpu);
        let mut behind = gpu_begin(gpu);
        encode_unary(&raw mut behind, add_one, &out);
        gpu_commit(&raw mut behind);
        let mut more = gpu_alloc(gpu, shared, MORE_BYTES);
        assert!(
            (*expert_ptr).evicted == 1 && !more.obj.is_null(),
            "an allocation past the limit evicts the idle expert"
        );
        assert_eq!(
            gpu_residency(gpu).buffers,
            0,
            "after the eviction, the expert's buffer has left its residency set"
        );
        encode_unary(&raw mut ahead, add_one, &out);
        gpu_commit(&raw mut ahead);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&out, 0),
            2,
            "both command buffers still run after the eviction"
        );

        let mut used = gpu_alloc(gpu, shared, 4);
        let page = used.allocated as u64;
        gpu_set_resident(&raw const used, 1);
        gpu_commit_residency(gpu);
        let held = memory_usage(memory).allocated;
        let mut c = gpu_begin(gpu);
        encode_unary(&raw mut c, add_one, &used);
        gpu_commit(&raw mut c);
        gpu_mark_to_free(&raw mut used);
        while memory_usage(memory).allocated == held {
            gpu_return_freed_memory(gpu);
        }
        assert_eq!(
            memory_usage(memory).allocated,
            held - page,
            "the marked buffer is freed after its work has finished, without a sync"
        );
        assert_eq!(
            gpu_residency(gpu).buffers,
            0,
            "the freed buffer leaves its residency set at once"
        );

        memory_set_eviction_callback(memory, None, ptr::null_mut());
        gpu_free(&raw mut more);
        gpu_free(&raw mut out);
        memory_slot_remove(&raw mut (*expert_ptr).slot);
        memory_free(memory);
        drop(expert);
        drop(cache);
    }
}

/// Tests non-blocking completion/signal checks, event notifications, open counts, and fatal invalid queries.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_finished() {
    /// Metal shader running a serial LCG loop so command buffer execution stays observable.
    const LIBRARY: &str = concat!(
        "#include <metal_stdlib>\n",
        "using namespace metal;\n",
        "kernel void slow(device uint *y [[buffer(0)]],\n",
        "                 constant uint &n [[buffer(1)]]) {\n",
        "  uint x = y[0];\n",
        "  for (uint i = 0; i < n; i++) x = x * 1664525u + 1013904223u;\n",
        "  y[0] = x;\n",
        "}\n",
    );
    /// Loop iteration count (~60 ms on one GPU thread on M5 Max).
    const SLOW_STEPS: u32 = 4_000_000;

    /// Encodes the slow kernel on `y`.
    unsafe fn encode_slow(c: *mut GpuCommandBuffer, kernel: c_int, y: &Buf) {
        let steps = SLOW_STEPS;
        // SAFETY: Caller supplies an active command buffer, valid `kernel`, and live `y`.
        unsafe {
            gpu_select_kernel(c, kernel);
            gpu_bind_buffer(c, 0, y, 0);
            gpu_copy_bytes(c, 1, (&raw const steps).cast::<c_void>(), size_of::<u32>());
            gpu_run_kernel(c, 1, 1, 1, 1, 1, 1);
        }
    }

    if let Ok(subcase) = std::env::var(SUBCASE_ENV) {
        // SAFETY: Isolated child process exercising fatal command-buffer completion queries.
        unsafe {
            let gpu = compile_gpu(LIBRARY);
            let c = gpu_begin(gpu);
            match subcase.as_str() {
                "open" => {
                    let _ = gpu_has_finished(gpu, c.number);
                }
                "never_begun" => gpu_wait_until_finished(gpu, c.number + 1),
                _ => {}
            }
        }
        return;
    }

    // SAFETY: All GPU, event, thread-event, and buffer handles stay valid until freed after sync.
    unsafe {
        let memory = memory_new();
        let gpu = compile_gpu(LIBRARY);
        let kernel = gpu_find_kernel(gpu, c"slow".as_ptr());
        let mut y = gpu_alloc(gpu, memory_shared(memory), 4);
        let event = gpu_event_new(gpu);

        let mut c = gpu_begin(gpu);
        encode_slow(&raw mut c, kernel, &y);
        let value = gpu_signal(&raw mut c, event);
        gpu_commit(&raw mut c);
        let running = gpu_has_finished(gpu, c.number) == 0;
        let unsignaled = gpu_has_signaled(event, value) == 0;
        gpu_wait_until_finished(gpu, c.number);
        assert!(
            running && gpu_has_finished(gpu, c.number) != 0,
            "a command buffer shows as unfinished while it runs, and finished after a wait for it"
        );
        assert!(
            unsignaled && gpu_has_signaled(event, value) != 0,
            "an event shows its value only once the GPU has signaled it"
        );
        gpu_sync(gpu);
        println!(
            "the slow kernel ran {:.1} ms",
            gpu_times(gpu).busy_seconds * 1e3
        );
        assert_ne!(
            gpu_has_finished(gpu, c.number),
            0,
            "a command buffer still shows as finished after it is checked"
        );

        let te = threads_event_new();
        let mut cn = gpu_begin(gpu);
        encode_slow(&raw mut cn, kernel, &y);
        let nv = gpu_signal(&raw mut cn, event);
        gpu_commit(&raw mut cn);
        let notified_sig = gpu_has_signaled(event, nv) == 0;
        while gpu_has_signaled(event, nv) == 0 {
            gpu_event_notify(event, nv, te);
            threads_event_wait(te);
        }
        assert!(
            notified_sig && gpu_has_signaled(event, nv) != 0,
            "gpu_event_notify wakes the waiter once the signal is reached"
        );
        gpu_sync(gpu);
        let _ = threads_event_take(te);

        let mut cf = gpu_begin(gpu);
        encode_slow(&raw mut cf, kernel, &y);
        gpu_commit(&raw mut cf);
        let notified_fin = gpu_has_finished(gpu, cf.number) == 0;
        while gpu_has_finished(gpu, cf.number) == 0 {
            gpu_notify_finished(gpu, cf.number, te);
            threads_event_wait(te);
        }
        assert!(
            notified_fin && gpu_has_finished(gpu, cf.number) != 0,
            "gpu_notify_finished wakes the waiter once the command buffer ends"
        );
        gpu_sync(gpu);
        threads_event_free(te);

        assert_eq!(
            gpu_count_uncommitted_in_queue(gpu),
            0,
            "no command buffer is open at first"
        );
        let mut detached = gpu_begin_detached(gpu);
        encode_slow(&raw mut detached, kernel, &y);
        assert_eq!(
            gpu_count_uncommitted_in_queue(gpu),
            0,
            "a detached command buffer is not counted as open in the queue"
        );
        let mut queued = gpu_begin(gpu);
        assert_eq!(
            gpu_count_uncommitted_in_queue(gpu),
            1,
            "a command buffer begun in the queue is counted until it is committed"
        );
        encode_slow(&raw mut queued, kernel, &y);
        gpu_commit(&raw mut queued);
        assert_eq!(
            gpu_count_uncommitted_in_queue(gpu),
            0,
            "committing it takes it out of the count"
        );
        gpu_wait_until_finished(gpu, queued.number);
        assert_ne!(
            gpu_has_finished(gpu, queued.number),
            0,
            "a command buffer finishes while a detached one begun before it is still open"
        );
        gpu_commit(&raw mut detached);
        gpu_sync(gpu);

        gpu_event_free(event);
        gpu_free(&raw mut y);
        memory_free(memory);
    }

    assert_dies_with(
        "core_ops::gpu_finished",
        "open",
        "still open",
        "checking a command buffer that is still open ends the program",
    );
    assert_dies_with(
        "core_ops::gpu_finished",
        "never_begun",
        "never begun",
        "waiting for a command buffer that was never begun ends the program",
    );
}

/// Tests Metal residency-set distribution, views, removal/re-add, 32-set balancing, sliding window, and 2 GiB KV page table free.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_residency_sets() {
    /// Metal shader copying one `uint` element between resident buffers.
    const LIBRARY: &str = concat!(
        "#include <metal_stdlib>\n",
        "using namespace metal;\n",
        "kernel void read_value(device const uint *x [[buffer(0)]],\n",
        "                       device uint *y [[buffer(1)]]) {\n",
        "  y[0] = x[0];\n",
        "}\n",
    );
    /// Residency set target size (1 MiB) holding one 768 KiB buffer, not two.
    const SET_BYTES: usize = 1 << 20;
    /// Individual buffer size exceeding half of `SET_BYTES` (768 KiB).
    const BUFFER_BYTES: usize = 768 << 10;
    /// Count of buffers balancing across Metal's 32 residency sets.
    const COUNT: usize = 80;
    /// Active resident window size sliding across `SLIDE` buffers.
    const WINDOW: usize = 100;
    /// Total buffers created for the sliding-window test.
    const SLIDE: usize = 300;
    /// Distinct sentinel value copied from resident buffer `a` to `b`.
    const SENTINEL: u32 = 123_456_789;

    if let Ok(subcase) = std::env::var(SUBCASE_ENV) {
        if subcase == "empty_buffer" {
            let empty = Buf::default();
            // SAFETY: Isolated child process expected to terminate on empty buffer.
            unsafe { gpu_set_resident(&raw const empty, 1) };
        }
        return;
    }

    let empty_out = spawn_subcase("core_ops::gpu_residency_sets", "empty_buffer");
    assert_eq!(
        empty_out.status.code(),
        Some(1),
        "setting an empty buffer resident ends the program"
    );

    // SAFETY: All GPU buffers and page-table allocations are freed before `memory_free`.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_gpu(LIBRARY);
        gpu_set_residency_set_bytes(gpu, SET_BYTES as u64);

        let mut a = gpu_alloc(gpu, slot, BUFFER_BYTES);
        let mut b = gpu_alloc(gpu, slot, BUFFER_BYTES);
        let a_alloc = a.allocated as u64;
        let b_alloc = b.allocated as u64;
        gpu_set_resident(&raw const a, 1);
        gpu_set_resident(&raw const b, 1);
        gpu_commit_residency(gpu);
        let mut r = gpu_residency(gpu);
        assert!(
            r.sets == 2
                && r.buffers == 2
                && r.bytes == a_alloc + b_alloc
                && r.largest_set == a_alloc,
            "two buffers that do not fit in one set go to two sets"
        );

        let mut view = a;
        view.off = 16;
        view.size -= 16;
        view.allocated = 0;
        gpu_set_resident(&raw const view, 1);
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        assert!(
            r.buffers == 2 && r.bytes == a_alloc + b_alloc,
            "a view adds nothing to the sets"
        );

        gpu_set_resident(&raw const a, 0);
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        assert!(
            r.buffers == 1 && r.bytes == b_alloc,
            "a removed buffer leaves its set"
        );
        gpu_set_resident(&raw const a, 1);
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        assert!(
            r.sets == 2 && r.buffers == 2,
            "a buffer added again goes to an empty set, not a new one"
        );

        write_u32_at(&a, 0, SENTINEL);
        let read = gpu_find_kernel(gpu, c"read_value".as_ptr());
        let mut c = gpu_begin(gpu);
        gpu_select_kernel(&raw mut c, read);
        gpu_bind_buffer(&raw mut c, 0, &raw const a, 0);
        gpu_bind_buffer(&raw mut c, 1, &raw const b, 0);
        gpu_run_kernel(&raw mut c, 1, 1, 1, 1, 1, 1);
        gpu_commit(&raw mut c);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&b, 0),
            SENTINEL,
            "the GPU reads what the CPU wrote to a resident buffer"
        );

        gpu_free(&raw mut a);
        r = gpu_residency(gpu);
        assert!(
            r.buffers == 2 && r.bytes == b_alloc,
            "a freed resident buffer stays held until the next commit"
        );
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        assert_eq!(
            r.buffers, 1,
            "at the commit, the freed buffer leaves its set"
        );
        gpu_free(&raw mut b);
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        assert!(
            r.buffers == 0 && r.bytes == 0,
            "freed buffers leave the sets"
        );

        let mut large = gpu_alloc(gpu, slot, 2 * SET_BYTES);
        let mut small = gpu_alloc(gpu, slot, 128 << 10);
        gpu_set_resident(&raw const large, 1);
        gpu_set_resident(&raw const small, 1);
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        assert!(
            r.sets == 2 && r.largest_set == large.allocated as u64,
            "a buffer larger than a set's bytes has a set to itself"
        );
        gpu_free(&raw mut large);
        gpu_free(&raw mut small);
        gpu_commit_residency(gpu);

        let mut many = vec![Buf::default(); COUNT];
        for item in &mut many {
            *item = gpu_alloc(gpu, slot, BUFFER_BYTES);
            gpu_set_resident(item, 1);
        }
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        let each = many[0].allocated as u64;
        assert!(
            r.sets == 32 && r.buffers == COUNT as u32 && r.bytes == (COUNT as u64) * each,
            "80 buffers share Metal's 32 sets"
        );
        assert_eq!(
            r.largest_set,
            3 * each,
            "past 32 sets, a buffer goes to the set that holds the fewest bytes"
        );
        let mut kept = true;
        for _round in 0..4 {
            for item in many.iter().step_by(2) {
                gpu_set_resident(item, 0);
            }
            gpu_commit_residency(gpu);
            r = gpu_residency(gpu);
            kept &= r.buffers == (COUNT / 2) as u32 && r.bytes == ((COUNT / 2) as u64) * each;
            for item in many.iter().step_by(2) {
                gpu_set_resident(item, 1);
            }
            gpu_commit_residency(gpu);
            r = gpu_residency(gpu);
            kept &= r.buffers == COUNT as u32 && r.bytes == (COUNT as u64) * each;
        }
        assert!(
            kept,
            "removing half of them and adding them again, four times, keeps the counts"
        );
        for item in &mut many {
            gpu_free(item);
        }
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        assert!(
            r.buffers == 0 && r.bytes == 0,
            "freeing them all empties the sets"
        );

        let mut slide = vec![Buf::default(); SLIDE];
        for item in &mut slide {
            *item = gpu_alloc(gpu, slot, 16 << 10);
        }
        for i in 0..SLIDE {
            gpu_set_resident(&raw const slide[i], 1);
            if i >= WINDOW {
                gpu_set_resident(&raw const slide[i - WINDOW], 0);
            }
        }
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        assert!(
            r.buffers == WINDOW as u32 && r.bytes == (WINDOW as u64) * (slide[0].allocated as u64),
            "a window of 100 resident buffers sliding over 300 keeps the counts"
        );
        for item in &mut slide {
            gpu_free(item);
        }
        gpu_commit_residency(gpu);
        r = gpu_residency(gpu);
        assert!(
            r.buffers == 0 && r.bytes == 0,
            "freeing the window's buffers empties the sets"
        );

        gpu_set_residency_set_bytes(gpu, 128u64 << 20);
        let kv_growth = StateGrowthPolicy {
            start_cap: 16,
            factor: 2,
            max_step: 64,
            align: 16,
            max_cap: 512,
        };
        let kv_layout = kv_page_layout_init(256, 512usize << 10, 16, kv_growth);
        let mut kv_table = KvPageTable::default();
        kv_page_table_init(
            &raw mut kv_table,
            kv_page_backend_gpu(gpu, slot),
            &raw const kv_layout,
        );
        assert_eq!(
            kv_page_table_prepare_write(&raw mut kv_table, 0, 256 * 256),
            1,
            "256 x 8 MiB KV page table allocates 2 GiB of resident buffers"
        );
        r = gpu_residency(gpu);
        assert!(
            r.buffers >= 256 && r.bytes >= (2u64 << 30),
            "KV pages join Metal residency sets"
        );
        let t0 = monotonic_seconds();
        kv_page_table_free(&raw mut kv_table);
        let free_ms = (monotonic_seconds() - t0) * 1e3;
        r = gpu_residency(gpu);
        println!(
            "kv_page_table_free 2 GiB (256 x 8 MiB pages): {:.2} ms, remaining resident buffers {} ({:.2} GiB)",
            free_ms,
            r.buffers,
            r.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        assert!(
            r.buffers == 0 && r.bytes == 0,
            "kv_page_table_free immediately removes freed KV pages from Metal residency sets"
        );
        memory_free(memory);
    }
}

/// Tests command buffer ordering, detached deferral, concurrent encoder barriers, parallel groups, and fatal misuse checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_order() {
    /// Metal shaders exercising serial ordering, concurrent parallel groups, indirect args, and GPU addresses.
    const LIBRARY: &str = concat!(
        "#include <metal_stdlib>\n",
        "using namespace metal;\n",
        "kernel void add_one(device uint *y [[buffer(0)]]) { y[0] += 1; }\n",
        "kernel void double_it(device uint *y [[buffer(0)]]) { y[0] *= 2; }\n",
        "kernel void write_val(device uint *out [[buffer(0)]],\n",
        "                      constant uint &v [[buffer(1)]],\n",
        "                      uint i [[thread_position_in_grid]]) {\n",
        "  out[i] = v + i;\n",
        "}\n",
        "kernel void sum_two(device const uint *a [[buffer(0)]],\n",
        "                    device const uint *b [[buffer(1)]],\n",
        "                    device uint *out [[buffer(2)]],\n",
        "                    uint i [[thread_position_in_grid]]) {\n",
        "  out[i] = a[i] + b[i];\n",
        "}\n",
        "kernel void fill_grid(device uint *grid [[buffer(0)]],\n",
        "                      device uint *dst [[buffer(1)]]) {\n",
        "  grid[0] = 4; grid[1] = 1; grid[2] = 1;\n",
        "  dst[0] = 7;\n",
        "}\n",
        "kernel void add_addr(device const ulong *ptr [[buffer(0)]],\n",
        "                     device uint *out [[buffer(1)]],\n",
        "                     uint tg [[threadgroup_position_in_grid]]) {\n",
        "  device const uint *src = (device const uint *)ptr[0];\n",
        "  out[tg] = src[0] + tg;\n",
        "}\n",
    );
    /// Vector length used for parallel write-then-sum barrier verification.
    const N: u32 = 1024;
    /// Base offset written into vector `a`.
    const VA: u32 = 10;
    /// Base offset written into vector `b`.
    const VB: u32 = 100;

    if let Ok(subcase) = std::env::var(SUBCASE_ENV) {
        // SAFETY: Isolated child process exercising fatal command-buffer state checks.
        unsafe {
            let gpu = compile_gpu(LIBRARY);
            let mut c = gpu_begin(gpu);
            gpu_commit(&raw mut c);
            match subcase.as_str() {
                "encode_committed" => gpu_run_kernel(&raw mut c, 1, 1, 1, 1, 1, 1),
                "commit_twice" => gpu_commit(&raw mut c),
                "parallel_unclosed" => {
                    let mut p = gpu_begin_concurrent(gpu);
                    gpu_parallel_begin(&raw mut p);
                    gpu_commit(&raw mut p);
                }
                "parallel_underflow" => {
                    let mut p = gpu_begin_concurrent(gpu);
                    gpu_parallel_end(&raw mut p);
                }
                _ => {}
            }
        }
        return;
    }

    // SAFETY: All GPU, event, and buffer handles stay valid until freed after final sync.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_gpu(LIBRARY);
        let add_one = gpu_find_kernel(gpu, c"add_one".as_ptr());
        let double_it = gpu_find_kernel(gpu, c"double_it".as_ptr());
        let mut y = gpu_alloc(gpu, slot, 4);

        write_u32_at(&y, 0, 1);
        let mut first = gpu_begin(gpu);
        let mut second = gpu_begin(gpu);
        encode_unary(&raw mut second, add_one, &y);
        gpu_commit(&raw mut second);
        encode_unary(&raw mut first, double_it, &y);
        gpu_commit(&raw mut first);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&y, 0),
            3,
            "a command buffer opened in the queue runs before those opened after it, though committed later"
        );

        write_u32_at(&y, 0, 1);
        let mut front = gpu_begin_detached(gpu);
        encode_unary(&raw mut front, double_it, &y);
        let mut cur = gpu_begin(gpu);
        encode_unary(&raw mut cur, add_one, &y);
        gpu_commit(&raw mut cur);
        gpu_commit(&raw mut front);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&y, 0),
            4,
            "a detached command buffer runs after those committed before it, though opened before them"
        );

        write_u32_at(&y, 0, 1);
        let mut empty = gpu_begin(gpu);
        let mut behind = gpu_begin(gpu);
        encode_unary(&raw mut behind, add_one, &y);
        gpu_commit(&raw mut behind);
        gpu_commit(&raw mut empty);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&y, 0),
            2,
            "committing a command buffer with nothing encoded lets the ones behind it run"
        );

        let mut used = gpu_alloc(gpu, slot, 4);
        let held = memory_usage(memory).allocated;
        let mut later = gpu_begin_detached(gpu);
        encode_unary(&raw mut later, add_one, &used);
        gpu_mark_to_free(&raw mut used);
        let mut other = gpu_begin(gpu);
        encode_unary(&raw mut other, add_one, &y);
        gpu_commit(&raw mut other);
        gpu_sync(gpu);
        let stayed = memory_usage(memory).allocated == held;
        gpu_commit(&raw mut later);
        gpu_sync(gpu);
        assert!(
            stayed && memory_usage(memory).allocated == held - y.allocated as u64,
            "a buffer that a detached command buffer uses stays counted until it has finished, though later ones finished first"
        );

        assert_dies_with(
            "core_ops::gpu_order",
            "encode_committed",
            "after it was committed",
            "encoding into a committed command buffer ends the program",
        );
        assert_dies_with(
            "core_ops::gpu_order",
            "commit_twice",
            "twice",
            "committing a command buffer twice ends the program",
        );
        assert_dies_with(
            "core_ops::gpu_order",
            "parallel_unclosed",
            "open parallel group",
            "committing with an open parallel group ends the program",
        );
        assert_dies_with(
            "core_ops::gpu_order",
            "parallel_underflow",
            "was not begun",
            "ending an unopened parallel group ends the program",
        );

        let write_val = gpu_find_kernel(gpu, c"write_val".as_ptr());
        let sum_two = gpu_find_kernel(gpu, c"sum_two".as_ptr());
        let fill_grid = gpu_find_kernel(gpu, c"fill_grid".as_ptr());
        let add_addr = gpu_find_kernel(gpu, c"add_addr".as_ptr());

        write_u32_at(&y, 0, 1);
        let mut expected: u32 = 1;
        let mut cc = gpu_begin_concurrent(gpu);
        for _ in 0..12 {
            encode_unary(&raw mut cc, add_one, &y);
            encode_unary(&raw mut cc, double_it, &y);
            expected = (expected + 1) * 2;
        }
        gpu_commit(&raw mut cc);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&y, 0),
            expected,
            "a concurrent encoder orders sequential dispatches by default"
        );

        let mut a = gpu_alloc(gpu, slot, (N as usize) * size_of::<u32>());
        let mut b = gpu_alloc(gpu, slot, (N as usize) * size_of::<u32>());
        let mut out = gpu_alloc(gpu, slot, (N as usize) * size_of::<u32>());
        let mut ind = gpu_alloc(gpu, slot, 3 * size_of::<u32>());
        let mut src = gpu_alloc(gpu, slot, size_of::<u32>());
        let mut ptr_buf = gpu_alloc(gpu, slot, size_of::<u64>());
        let mut ind_out = gpu_alloc(gpu, slot, 4 * size_of::<u32>());
        ptr::write_bytes(a.ptr, 0, a.size);
        ptr::write_bytes(b.ptr, 0, b.size);
        ptr::write_bytes(out.ptr, 0, out.size);
        ptr::write_bytes(ind.ptr, 0, ind.size);
        ptr::write_bytes(src.ptr, 0, src.size);
        ptr::write_bytes(ind_out.ptr, 0, ind_out.size);
        gpu_set_resident(&raw const src, 1);
        gpu_commit_residency(gpu);
        *ptr_buf.ptr.cast::<u64>() = src.address;

        let va = VA;
        let vb = VB;
        let ev = gpu_event_new(gpu);
        cc = gpu_begin_concurrent(gpu);
        gpu_parallel_begin(&raw mut cc);
        gpu_select_kernel(&raw mut cc, write_val);
        gpu_bind_buffer(&raw mut cc, 0, &raw const a, 0);
        gpu_copy_bytes(
            &raw mut cc,
            1,
            (&raw const va).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(&raw mut cc, N / 64, 1, 1, 64, 1, 1);
        gpu_bind_buffer(&raw mut cc, 0, &raw const b, 0);
        gpu_copy_bytes(
            &raw mut cc,
            1,
            (&raw const vb).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(&raw mut cc, N / 64, 1, 1, 64, 1, 1);
        gpu_select_kernel(&raw mut cc, fill_grid);
        gpu_bind_buffer(&raw mut cc, 0, &raw const ind, 0);
        gpu_bind_buffer(&raw mut cc, 1, &raw const src, 0);
        gpu_run_kernel(&raw mut cc, 1, 1, 1, 1, 1, 1);
        gpu_barrier(&raw mut cc);
        gpu_select_kernel(&raw mut cc, sum_two);
        gpu_bind_buffer(&raw mut cc, 0, &raw const a, 0);
        gpu_bind_buffer(&raw mut cc, 1, &raw const b, 0);
        gpu_bind_buffer(&raw mut cc, 2, &raw const out, 0);
        gpu_run_kernel(&raw mut cc, N / 64, 1, 1, 64, 1, 1);
        gpu_select_kernel(&raw mut cc, add_addr);
        gpu_bind_buffer(&raw mut cc, 0, &raw const ptr_buf, 0);
        gpu_bind_buffer(&raw mut cc, 1, &raw const ind_out, 0);
        gpu_run_kernel_indirect(&raw mut cc, &raw const ind, 0, 1, 1, 1);
        gpu_parallel_end(&raw mut cc);
        let sig = gpu_signal(&raw mut cc, ev);
        let stayed_concurrent = cc.concurrent == 1;
        write_u32_at(&y, 0, 5);
        encode_unary(&raw mut cc, double_it, &y);
        encode_unary(&raw mut cc, add_one, &y);
        gpu_commit(&raw mut cc);
        gpu_sync(gpu);

        let out_slice = core::slice::from_raw_parts(out.ptr.cast::<u32>(), N as usize);
        let sum_ok = out_slice
            .iter()
            .enumerate()
            .all(|(i, &val)| val == va + vb + 2 * (i as u32));
        let ind_slice = core::slice::from_raw_parts(ind_out.ptr.cast::<u32>(), 4);
        let ind_ok = ind_slice
            .iter()
            .enumerate()
            .all(|(i, &val)| val == 7 + (i as u32));
        assert!(
            sum_ok,
            "gpu_barrier orders parallel writes before later reads"
        );
        assert!(
            ind_ok,
            "gpu_barrier orders indirect dispatch args and GPU addresses"
        );
        assert!(
            sig == 1 && stayed_concurrent && read_u32_at(&y, 0) == 11,
            "gpu_signal preserves concurrent mode and orders later dispatches"
        );

        write_u32_at(&y, 0, 3);
        let mut ser = gpu_begin(gpu);
        gpu_parallel_begin(&raw mut ser);
        encode_unary(&raw mut ser, add_one, &y);
        gpu_barrier(&raw mut ser);
        encode_unary(&raw mut ser, double_it, &y);
        gpu_parallel_end(&raw mut ser);
        gpu_commit(&raw mut ser);
        gpu_sync(gpu);
        assert_eq!(
            read_u32_at(&y, 0),
            8,
            "parallel helpers and barriers work cleanly on serial command buffers"
        );

        gpu_event_free(ev);
        gpu_free(&raw mut a);
        gpu_free(&raw mut b);
        gpu_free(&raw mut out);
        gpu_free(&raw mut ind);
        gpu_free(&raw mut src);
        gpu_free(&raw mut ptr_buf);
        gpu_free(&raw mut ind_out);
        gpu_commit_residency(gpu);
        gpu_free(&raw mut y);
        memory_free(memory);
    }
}

/// Synthetic video clip frame count (1 s at 24 fps).
const VIDEO_TEST_FRAMES: i32 = 24;
/// Synthetic video clip frame width in pixels.
const VIDEO_TEST_W: i32 = 64;
/// Synthetic video clip frame height in pixels.
const VIDEO_TEST_H: i32 = 64;
/// Synthetic video clip frame rate in frames per second.
const VIDEO_TEST_FPS: i32 = 24;
/// Synthetic stereo audio sample rate in Hz.
const VIDEO_TEST_SR: i32 = 32_000;
/// Left synthetic test tone frequency in Hz.
const FREQ_LEFT: f64 = 440.0;
/// Right synthetic test tone frequency in Hz.
const FREQ_RIGHT: f64 = 880.0;
/// Peak amplitude of synthetic stereo sine waves.
const TONE_AMP: f32 = 0.5;
/// Active RGB channel level for solid synthetic test frames.
const COLOR_ON: u8 = 220;
/// Inactive RGB channel level for solid synthetic test frames.
const COLOR_OFF: u8 = 20;
/// Smallest valid encoded MP4 byte length.
const MIN_MP4_BYTES: usize = 64;
/// Byte offset of the ISO BMFF `ftyp` header tag.
const FTYP_OFFSET: usize = 4;
/// Frame count for short silent MP4 test clips.
const SILENT_FRAMES: i32 = 8;
/// Maximum RGB channel error tolerated across H.264 YUV420 lossy compression.
const MAX_COLOR_DIFF: i32 = 24;
/// Minimum RMS energy expected in each decoded stereo channel.
const MIN_AUDIO_RMS: f64 = 0.15;
/// Delay in microseconds before the cancellation worker signals abort.
const CANCEL_WORKER_DELAY_US: u64 = 5_000;

/// Builds alternating solid red, green, and blue RGB24 frames.
fn make_test_frames(count: i32, width: i32, height: i32) -> Vec<u8> {
    let ch = VIDEO_RGB_CHANNELS as usize;
    let fbytes = (width as usize) * (height as usize) * ch;
    let mut rgb = vec![0u8; (count as usize) * fbytes];
    for f in 0..(count as usize) {
        let color = [
            if f.is_multiple_of(ch) {
                COLOR_ON
            } else {
                COLOR_OFF
            },
            if f % ch == 1 { COLOR_ON } else { COLOR_OFF },
            if f % ch == 2 { COLOR_ON } else { COLOR_OFF },
        ];
        let frame = &mut rgb[f * fbytes..(f + 1) * fbytes];
        frame.as_chunks_mut::<3>().0.fill(color);
    }
    rgb
}

/// Builds planar stereo FP32 sine waves `[2, samples]` at `sample_rate`.
fn make_test_audio(samples: i32, sample_rate: i32) -> Vec<f32> {
    let n = samples as usize;
    let mut pcm = vec![0.0_f32; n * (VIDEO_AUDIO_CHANNELS as usize)];
    let (left, right) = pcm.split_at_mut(n);
    for i in 0..n {
        let t = (i as f64) / (sample_rate as f64);
        left[i] = TONE_AMP * ((TAU * FREQ_LEFT * t).sin() as f32);
        right[i] = TONE_AMP * ((TAU * FREQ_RIGHT * t).sin() as f32);
    }
    pcm
}

/// Computes the RMS amplitude of one PCM channel slice.
fn channel_rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum / (samples.len() as f64)).sqrt()
}

/// Encodes RGB24 frames (and optional planar stereo PCM) as MP4 with default timeout.
fn encode_mp4_default(
    rgb: &[u8],
    frames: i32,
    width: i32,
    height: i32,
    fps: i32,
    audio: Option<(&[f32], i32, i32)>,
) -> Result<Vec<u8>, String> {
    let (audio_ptr, audio_samples, sample_rate) = match audio {
        Some((pcm, samples, sr)) => (pcm.as_ptr(), samples, sr),
        None => (ptr::null(), 0, 0),
    };
    let mut len: usize = 0;
    let mut err: *const c_char = ptr::null();
    // SAFETY: Input slices and output pointers stay valid across the synchronous encode call.
    unsafe {
        let raw = video_encode_mp4_with_timeout(
            rgb.as_ptr(),
            frames,
            width,
            height,
            fps,
            audio_ptr,
            audio_samples,
            sample_rate,
            VIDEO_ENCODE_DEFAULT_TIMEOUT_S,
            ptr::null(),
            &raw mut len,
            &raw mut err,
        );
        if raw.is_null() {
            return Err(c_err_string(err));
        }
        let out = core::slice::from_raw_parts(raw, len).to_vec();
        libc::free(raw.cast::<c_void>());
        Ok(out)
    }
}

/// Decodes an MP4 buffer with unbounded default options matching `video_decode_mp4`.
unsafe fn decode_mp4_default(
    data: &[u8],
    target_fps: i32,
    target_sample_rate: i32,
    out: *mut VideoDecoded,
    err: *mut *const c_char,
) -> c_int {
    // SAFETY: Caller supplies writable `out` and `err`; `data` stays valid during the call.
    unsafe {
        video_decode_mp4_bounded(
            data.as_ptr().cast::<c_void>(),
            data.len(),
            target_fps,
            target_sample_rate,
            ptr::null(),
            out,
            err,
        )
    }
}

/// Decodes an audio track with default timeout matching `audio_decode_pcm`.
unsafe fn decode_audio_default(
    data: &[u8],
    target_sample_rate: i32,
    out_samples: *mut c_int,
    err: *mut *const c_char,
) -> *mut f32 {
    // SAFETY: Caller supplies writable `out_samples` and `err`; `data` stays valid during the call.
    unsafe {
        audio_decode_pcm_with_timeout(
            data.as_ptr().cast::<c_void>(),
            data.len(),
            target_sample_rate,
            0.0,
            ptr::null(),
            out_samples,
            err,
        )
    }
}

/// Verifies MP4 round-trip with both H.264 video and stereo AAC audio tracks.
fn check_mp4_av_roundtrip() {
    /// Target mono resampling rate in Hz for speech audio decode check.
    const MONO_SR: i32 = 16_000;
    /// Maximum seconds accepted in the mono decode check.
    const MONO_MAX_SEC: i32 = 10;

    let rgb = make_test_frames(VIDEO_TEST_FRAMES, VIDEO_TEST_W, VIDEO_TEST_H);
    let pcm = make_test_audio(VIDEO_TEST_SR, VIDEO_TEST_SR);
    let mp4 = encode_mp4_default(
        &rgb,
        VIDEO_TEST_FRAMES,
        VIDEO_TEST_W,
        VIDEO_TEST_H,
        VIDEO_TEST_FPS,
        Some((&pcm, VIDEO_TEST_SR, VIDEO_TEST_SR)),
    )
    .expect("av mp4 encoded");
    assert!(
        mp4.len() > MIN_MP4_BYTES && &mp4[FTYP_OFFSET..FTYP_OFFSET + 4] == b"ftyp",
        "av mp4 has ftyp box"
    );

    // SAFETY: `dec` and returned C buffers are valid and freed before return.
    unsafe {
        let mut dec = VideoDecoded::default();
        let mut err: *const c_char = ptr::null();
        let ok = decode_mp4_default(
            &mp4,
            VIDEO_TEST_FPS,
            VIDEO_TEST_SR,
            &raw mut dec,
            &raw mut err,
        );
        assert_eq!(ok, 1, "av mp4 decoded: {}", c_err_string(err));
        assert!(
            dec.width == VIDEO_TEST_W && dec.height == VIDEO_TEST_H,
            "decoded dimensions"
        );
        assert!(
            (VIDEO_TEST_FRAMES - 1..=VIDEO_TEST_FRAMES + 1).contains(&dec.frame_count),
            "decoded frame count"
        );
        assert!(
            !dec.audio_pcm.is_null()
                && dec.audio_sample_rate == VIDEO_TEST_SR
                && dec.audio_samples >= VIDEO_TEST_SR / 2,
            "decoded audio metadata"
        );

        let ch = VIDEO_RGB_CHANNELS as usize;
        let fbytes = (VIDEO_TEST_W as usize) * (VIDEO_TEST_H as usize) * ch;
        let center = ((VIDEO_TEST_H as usize / 2) * (VIDEO_TEST_W as usize)
            + (VIDEO_TEST_W as usize / 2))
            * ch;
        let decoded_rgb = core::slice::from_raw_parts(dec.rgb, (dec.frame_count as usize) * fbytes);
        let mut color_ok = true;
        for f in 0..ch.min(dec.frame_count as usize) {
            let orig = &rgb[f * fbytes + center..f * fbytes + center + ch];
            let got = &decoded_rgb[f * fbytes + center..f * fbytes + center + ch];
            for c in 0..ch {
                if (i32::from(orig[c]) - i32::from(got[c])).abs() > MAX_COLOR_DIFF {
                    color_ok = false;
                }
            }
        }
        assert!(color_ok, "decoded frame colors match input");

        let n_audio = dec.audio_samples as usize;
        let left = core::slice::from_raw_parts(dec.audio_pcm, n_audio);
        let right = core::slice::from_raw_parts(dec.audio_pcm.add(n_audio), n_audio);
        assert!(
            channel_rms(left) > MIN_AUDIO_RMS && channel_rms(right) > MIN_AUDIO_RMS,
            "both stereo channels carry audio"
        );
        let diff_sum: f64 = left
            .iter()
            .zip(right.iter())
            .map(|(&l, &r)| {
                let d = f64::from(l) - f64::from(r);
                d * d
            })
            .sum();
        assert!(
            (diff_sum / (n_audio as f64)).sqrt() > MIN_AUDIO_RMS,
            "stereo channels stay distinct"
        );

        let mut a_samples: c_int = 0;
        err = ptr::null();
        let only_audio =
            decode_audio_default(&mp4, VIDEO_TEST_SR, &raw mut a_samples, &raw mut err);
        assert!(
            !only_audio.is_null()
                && a_samples == dec.audio_samples
                && channel_rms(core::slice::from_raw_parts(only_audio, a_samples as usize))
                    > MIN_AUDIO_RMS,
            "standalone audio_decode_pcm matches track"
        );
        libc::free(only_audio.cast::<c_void>());

        let mut mono_samples: c_int = 0;
        err = ptr::null();
        let mono = audio_decode_pcm_mono(
            mp4.as_ptr().cast::<c_void>(),
            mp4.len(),
            MONO_SR,
            MONO_MAX_SEC,
            &raw mut mono_samples,
            &raw mut err,
        );
        assert!(
            !mono.is_null()
                && (MONO_SR / 2..=MONO_SR * 2).contains(&mono_samples)
                && channel_rms(core::slice::from_raw_parts(mono, mono_samples as usize))
                    > MIN_AUDIO_RMS,
            "audio_decode_pcm_mono downmixes and resamples to 16 kHz"
        );
        libc::free(mono.cast::<c_void>());
        video_decoded_free(&raw mut dec);
    }
}

/// Verifies silent (video-only) MP4 encoding, decoding, and corrupt input refusal.
fn check_mp4_video_only_and_corrupt() {
    let rgb = make_test_frames(SILENT_FRAMES, VIDEO_TEST_W, VIDEO_TEST_H);
    let mp4 = encode_mp4_default(
        &rgb,
        SILENT_FRAMES,
        VIDEO_TEST_W,
        VIDEO_TEST_H,
        VIDEO_TEST_FPS,
        None,
    )
    .expect("video-only mp4 encoded");
    assert!(mp4.len() > MIN_MP4_BYTES, "video-only mp4 encoded");

    // SAFETY: Stack outputs and input slices stay valid during each synchronous shim call.
    unsafe {
        let mut dec = VideoDecoded::default();
        let mut err: *const c_char = ptr::null();
        let ok = decode_mp4_default(
            &mp4,
            VIDEO_TEST_FPS,
            VIDEO_TEST_SR,
            &raw mut dec,
            &raw mut err,
        );
        assert!(
            ok == 1
                && dec.width == VIDEO_TEST_W
                && dec.height == VIDEO_TEST_H
                && dec.audio_pcm.is_null()
                && dec.audio_samples == 0,
            "video-only mp4 decoded without audio"
        );
        video_decoded_free(&raw mut dec);

        let garbage = b"not a video file at all\0";
        err = ptr::null();
        assert!(
            decode_mp4_default(
                garbage,
                VIDEO_TEST_FPS,
                VIDEO_TEST_SR,
                &raw mut dec,
                &raw mut err
            ) == 0
                && !err.is_null(),
            "corrupt video refused"
        );

        err = ptr::null();
        let mut samples: c_int = 0;
        assert!(
            decode_audio_default(garbage, VIDEO_TEST_SR, &raw mut samples, &raw mut err).is_null()
                && !err.is_null(),
            "corrupt audio refused"
        );
    }
}

/// Verifies encoder timeout, concurrent atomic cancellation, pre-cancellation, and unsupported AAC rate.
fn check_mp4_encode_failure_returns_promptly() {
    /// Sample rate accepted by argument validation (96 kHz) but rejected by AVFoundation AAC.
    const BAD_SR: i32 = 96_000;
    /// Frame count for the longer encode exercised by timeout and concurrent cancellation.
    const LONG_FRAMES: i32 = 120;
    /// Frame width in pixels for the longer encode.
    const LONG_W: i32 = 256;
    /// Frame height in pixels for the longer encode.
    const LONG_H: i32 = 256;

    let rgb = make_test_frames(SILENT_FRAMES, VIDEO_TEST_W, VIDEO_TEST_H);
    let pcm = make_test_audio(BAD_SR / 4, BAD_SR);
    let long_rgb = make_test_frames(LONG_FRAMES, LONG_W, LONG_H);
    let mut len: usize = 0;
    let mut err: *const c_char = ptr::null();

    // SAFETY: All slices and output pointers stay valid across each synchronous encode call.
    unsafe {
        let mp4 = video_encode_mp4_with_timeout(
            rgb.as_ptr(),
            SILENT_FRAMES,
            VIDEO_TEST_W,
            VIDEO_TEST_H,
            VIDEO_TEST_FPS,
            pcm.as_ptr(),
            BAD_SR / 4,
            BAD_SR,
            3.0,
            ptr::null(),
            &raw mut len,
            &raw mut err,
        );
        assert!(
            mp4.is_null() && !err.is_null(),
            "unsupported AAC sample rate returns error cleanly without crashing"
        );
        libc::free(mp4.cast::<c_void>());

        len = 0;
        err = ptr::null();
        let timed_out = video_encode_mp4_with_timeout(
            long_rgb.as_ptr(),
            LONG_FRAMES,
            LONG_W,
            LONG_H,
            VIDEO_TEST_FPS,
            ptr::null(),
            0,
            0,
            1e-6,
            ptr::null(),
            &raw mut len,
            &raw mut err,
        );
        assert!(
            timed_out.is_null() && !err.is_null() && c_err_string(err).contains("timed out"),
            "expired MP4 encode deadline aborts cleanly with timeout error"
        );
        libc::free(timed_out.cast::<c_void>());
    }

    let live_cancel = AtomicI32::new(0);
    len = 0;
    err = ptr::null();
    let raced = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_micros(CANCEL_WORKER_DELAY_US));
            live_cancel.store(1, Ordering::Release);
        });
        // SAFETY: `long_rgb`, `live_cancel`, `len`, and `err` remain valid until the scope joins.
        unsafe {
            video_encode_mp4_with_timeout(
                long_rgb.as_ptr(),
                LONG_FRAMES,
                LONG_W,
                LONG_H,
                VIDEO_TEST_FPS,
                ptr::null(),
                0,
                0,
                10.0,
                &raw const live_cancel,
                &raw mut len,
                &raw mut err,
            )
        }
    });

    // SAFETY: `raced` and `aborted` are either null or C-heap allocations returned by the shim.
    unsafe {
        assert!(
            !raced.is_null() || (!err.is_null() && c_err_string(err).contains("cancelled")),
            "concurrent atomic cancellation either aborts cleanly or lets fast encode finish without racing"
        );
        libc::free(raced.cast::<c_void>());

        let cancelled = AtomicI32::new(1);
        len = 0;
        err = ptr::null();
        let aborted = video_encode_mp4_with_timeout(
            rgb.as_ptr(),
            SILENT_FRAMES,
            VIDEO_TEST_W,
            VIDEO_TEST_H,
            VIDEO_TEST_FPS,
            ptr::null(),
            0,
            0,
            5.0,
            &raw const cancelled,
            &raw mut len,
            &raw mut err,
        );
        assert!(
            aborted.is_null() && !err.is_null() && c_err_string(err).contains("cancelled"),
            "cancelled MP4 encode aborts cleanly with cancellation error"
        );
        libc::free(aborted.cast::<c_void>());
    }
}

/// Target geometry and observed metadata passed to `configure_resize_target`.
#[repr(C)]
struct ResizeTestCtx {
    /// Desired output frame width in pixels.
    dst_w: c_int,
    /// Desired output frame height in pixels.
    dst_h: c_int,
    /// Non-zero to refuse before frame buffer allocation.
    refuse: c_int,
    /// Observed source width reported by the decoder.
    seen_src_w: c_int,
    /// Observed source height reported by the decoder.
    seen_src_h: c_int,
    /// Observed frame limit reported by the decoder.
    seen_max_frames: c_int,
}

/// Configures bounded video decoding to resize frames or refuse pre-allocation.
unsafe extern "C" fn configure_resize_target(
    src_w: c_int,
    src_h: c_int,
    max_frames: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
    context: *mut c_void,
    error: *mut *const c_char,
) -> c_int {
    // SAFETY: Decoder passes the `ResizeTestCtx` context and writable output pointers.
    unsafe {
        let ctx = &mut *context.cast::<ResizeTestCtx>();
        ctx.seen_src_w = src_w;
        ctx.seen_src_h = src_h;
        ctx.seen_max_frames = max_frames;
        if ctx.refuse != 0 {
            if !error.is_null() {
                *error = c"budget refused before decode".as_ptr();
            }
            return 0;
        }
        *out_w = ctx.dst_w;
        *out_h = ctx.dst_h;
        1
    }
}

/// Builds a gradient RGB24 frame sequence with distinct pixel values across frames and coordinates.
fn make_gradient_frames(count: i32, width: i32, height: i32) -> Vec<u8> {
    let ch = VIDEO_RGB_CHANNELS as usize;
    let w = width as usize;
    let h = height as usize;
    let fbytes = w * h * ch;
    let mut rgb = vec![0u8; (count as usize) * fbytes];
    for f in 0..(count as usize) {
        let dst = &mut rgb[f * fbytes..(f + 1) * fbytes];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * ch;
                dst[off] = ((x * 2 + f * 5) & 0xff) as u8;
                dst[off + 1] = ((y * 2 + f * 3) & 0xff) as u8;
                dst[off + 2] = ((x + y + f * 7) & 0xff) as u8;
            }
        }
    }
    rgb
}

/// Verifies bounded decoding stops at `max_frames`, matches post-decode Lanczos bit-for-bit, and honors refusal.
fn check_mp4_bounded_decode_and_resize() {
    /// Source clip frame count.
    const SRC_FRAMES: i32 = 48;
    /// Source clip width in pixels.
    const SRC_W: i32 = 128;
    /// Source clip height in pixels.
    const SRC_H: i32 = 128;
    /// Maximum frames requested from bounded decode.
    const MAX_FRAMES: i32 = 12;
    /// Target resized width in pixels.
    const DST_W: i32 = 64;
    /// Target resized height in pixels.
    const DST_H: i32 = 64;

    let src_rgb = make_gradient_frames(SRC_FRAMES, SRC_W, SRC_H);
    let mp4 = encode_mp4_default(&src_rgb, SRC_FRAMES, SRC_W, SRC_H, VIDEO_TEST_FPS, None)
        .expect("48-frame test mp4 encoded");
    assert!(mp4.len() > MIN_MP4_BYTES, "48-frame test mp4 encoded");

    // SAFETY: All decoded handles, callback contexts, and Lanczos buffers are freed before return.
    unsafe {
        let mut full = VideoDecoded::default();
        let mut err: *const c_char = ptr::null();
        assert!(
            decode_mp4_default(&mp4, VIDEO_TEST_FPS, 0, &raw mut full, &raw mut err) == 1
                && full.frame_count >= MAX_FRAMES
                && full.width == SRC_W
                && full.height == SRC_H,
            "unbounded reference decode succeeds"
        );

        let mut ctx = ResizeTestCtx {
            dst_w: DST_W,
            dst_h: DST_H,
            refuse: 0,
            seen_src_w: 0,
            seen_src_h: 0,
            seen_max_frames: 0,
        };
        let opts = VideoDecodeOptions {
            max_frames: MAX_FRAMES,
            configure: Some(configure_resize_target),
            configure_ctx: (&raw mut ctx).cast::<c_void>(),
            resize_rgb: Some(image_resize_rgb_lanczos),
            track_timeout_seconds: 0.0,
            cancelled: ptr::null(),
        };
        let mut bounded = VideoDecoded::default();
        err = ptr::null();
        assert_eq!(
            video_decode_mp4_bounded(
                mp4.as_ptr().cast::<c_void>(),
                mp4.len(),
                VIDEO_TEST_FPS,
                0,
                &raw const opts,
                &raw mut bounded,
                &raw mut err,
            ),
            1,
            "bounded resized decode succeeds"
        );
        assert!(
            ctx.seen_src_w == SRC_W && ctx.seen_src_h == SRC_H && ctx.seen_max_frames == MAX_FRAMES,
            "configure callback receives source geometry and frame limit"
        );
        assert!(
            bounded.frame_count == MAX_FRAMES
                && bounded.frame_cap == MAX_FRAMES
                && bounded.width == DST_W
                && bounded.height == DST_H,
            "bounded decode returns exact frame cap and target dimensions"
        );

        let ch = VIDEO_RGB_CHANNELS as usize;
        let src_fbytes = (SRC_W as usize) * (SRC_H as usize) * ch;
        let dst_fbytes = (DST_W as usize) * (DST_H as usize) * ch;
        let mut exact =
            bounded.frame_count == MAX_FRAMES && bounded.width == DST_W && bounded.height == DST_H;
        for f in 0..(MAX_FRAMES as usize) {
            if !exact {
                break;
            }
            let expected =
                image_resize_rgb_lanczos(full.rgb.add(f * src_fbytes), SRC_W, SRC_H, DST_W, DST_H);
            if expected.is_null() {
                exact = false;
            } else {
                let exp_slice = core::slice::from_raw_parts(expected, dst_fbytes);
                let got_slice =
                    core::slice::from_raw_parts(bounded.rgb.add(f * dst_fbytes), dst_fbytes);
                if exp_slice != got_slice {
                    exact = false;
                }
                libc::free(expected.cast::<c_void>());
            }
        }
        assert!(
            exact,
            "on-arrival resized frames match post-decode Lanczos bit-for-bit"
        );

        let mut refuse_ctx = ResizeTestCtx {
            dst_w: DST_W,
            dst_h: DST_H,
            refuse: 1,
            seen_src_w: 0,
            seen_src_h: 0,
            seen_max_frames: 0,
        };
        let refuse_opts = VideoDecodeOptions {
            max_frames: MAX_FRAMES,
            configure: Some(configure_resize_target),
            configure_ctx: (&raw mut refuse_ctx).cast::<c_void>(),
            resize_rgb: Some(image_resize_rgb_lanczos),
            track_timeout_seconds: 0.0,
            cancelled: ptr::null(),
        };
        let mut refused = VideoDecoded::default();
        err = ptr::null();
        assert!(
            video_decode_mp4_bounded(
                mp4.as_ptr().cast::<c_void>(),
                mp4.len(),
                VIDEO_TEST_FPS,
                0,
                &raw const refuse_opts,
                &raw mut refused,
                &raw mut err,
            ) == 0
                && refused.rgb.is_null()
                && !err.is_null()
                && c_err_string(err).contains("budget refused"),
            "pre-allocation configure refusal stops decode without allocating"
        );

        video_decoded_free(&raw mut refused);
        video_decoded_free(&raw mut bounded);
        video_decoded_free(&raw mut full);
    }
}

/// Verifies decoding a shorter clip shrinks the frame buffer instead of retaining doubling slack.
fn check_mp4_decode_shrinks_buffer_capacity() {
    /// Actual clip frame count shorter than `LIMIT_FRAMES`.
    const CLIP_FRAMES: i32 = 56;
    /// Frame limit triggering dynamic growth before final shrink.
    const LIMIT_FRAMES: i32 = 124;
    /// Allowed allocator rounding slack expressed in frames.
    const SLACK_FRAMES: i32 = 4;

    let src_rgb = make_gradient_frames(CLIP_FRAMES, VIDEO_TEST_W, VIDEO_TEST_H);
    let mp4 = encode_mp4_default(
        &src_rgb,
        CLIP_FRAMES,
        VIDEO_TEST_W,
        VIDEO_TEST_H,
        VIDEO_TEST_FPS,
        None,
    )
    .expect("56-frame test mp4 encoded");
    assert!(mp4.len() > MIN_MP4_BYTES, "56-frame test mp4 encoded");

    // SAFETY: `dec` is initialized by `video_decode_mp4_bounded` and freed before return.
    unsafe {
        let opts = VideoDecodeOptions {
            max_frames: LIMIT_FRAMES,
            configure: None,
            configure_ctx: ptr::null_mut(),
            resize_rgb: None,
            track_timeout_seconds: 0.0,
            cancelled: ptr::null(),
        };
        let mut dec = VideoDecoded::default();
        let mut err: *const c_char = ptr::null();
        assert_eq!(
            video_decode_mp4_bounded(
                mp4.as_ptr().cast::<c_void>(),
                mp4.len(),
                VIDEO_TEST_FPS,
                0,
                &raw const opts,
                &raw mut dec,
                &raw mut err,
            ),
            1,
            "56-frame bounded decode succeeds"
        );
        let fbytes =
            (VIDEO_TEST_W as usize) * (VIDEO_TEST_H as usize) * (VIDEO_RGB_CHANNELS as usize);
        let alloc_bytes = malloc_size(dec.rgb.cast::<c_void>());
        let max_expected = ((dec.frame_count + SLACK_FRAMES) as usize) * fbytes;
        assert!(
            (CLIP_FRAMES - 1..=CLIP_FRAMES + 1).contains(&dec.frame_count)
                && dec.frame_cap == dec.frame_count
                && alloc_bytes <= max_expected,
            "decoded frame buffer shrinks to frame_count without retaining 96-frame doubling capacity"
        );
        video_decoded_free(&raw mut dec);
    }
}

/// Runs the global `shutdown_request()` abort check inside an isolated subprocess.
fn check_media_decode_shutdown_child() {
    let rgb = make_test_frames(SILENT_FRAMES, VIDEO_TEST_W, VIDEO_TEST_H);
    let pcm = make_test_audio(VIDEO_TEST_SR / 4, VIDEO_TEST_SR);
    let mp4 = encode_mp4_default(
        &rgb,
        SILENT_FRAMES,
        VIDEO_TEST_W,
        VIDEO_TEST_H,
        VIDEO_TEST_FPS,
        Some((&pcm, VIDEO_TEST_SR / 4, VIDEO_TEST_SR)),
    )
    .expect("shutdown test mp4 encoded");
    assert!(mp4.len() > MIN_MP4_BYTES, "shutdown test mp4 encoded");

    shutdown_request();

    // SAFETY: Stack descriptors stay valid across synchronous shim calls.
    unsafe {
        let mut dec = VideoDecoded::default();
        let mut err: *const c_char = ptr::null();
        assert!(
            decode_mp4_default(
                &mp4,
                VIDEO_TEST_FPS,
                VIDEO_TEST_SR,
                &raw mut dec,
                &raw mut err
            ) == 0
                && !err.is_null()
                && c_err_string(err).contains("cancelled"),
            "video track discovery aborts promptly when shutdown is requested"
        );
        video_decoded_free(&raw mut dec);

        let mut samples: c_int = 0;
        err = ptr::null();
        let got = decode_audio_default(&mp4, VIDEO_TEST_SR, &raw mut samples, &raw mut err);
        assert!(
            got.is_null() && !err.is_null() && c_err_string(err).contains("cancelled"),
            "audio track discovery aborts promptly when shutdown is requested"
        );
        libc::free(got.cast::<c_void>());
    }
}

/// Verifies track discovery respects a tiny timeout deadline and aborts on shutdown.
fn check_media_decode_aborts_on_timeout_and_shutdown() {
    let rgb = make_test_frames(SILENT_FRAMES, VIDEO_TEST_W, VIDEO_TEST_H);
    let pcm = make_test_audio(VIDEO_TEST_SR / 4, VIDEO_TEST_SR);
    let mp4 = encode_mp4_default(
        &rgb,
        SILENT_FRAMES,
        VIDEO_TEST_W,
        VIDEO_TEST_H,
        VIDEO_TEST_FPS,
        Some((&pcm, VIDEO_TEST_SR / 4, VIDEO_TEST_SR)),
    )
    .expect("shutdown test mp4 encoded");
    assert!(mp4.len() > MIN_MP4_BYTES, "shutdown test mp4 encoded");

    // SAFETY: Stack outputs and encoded slice remain valid across synchronous calls.
    unsafe {
        let tiny_timeout = VideoDecodeOptions {
            max_frames: 0,
            configure: None,
            configure_ctx: ptr::null_mut(),
            resize_rgb: None,
            track_timeout_seconds: 1e-9,
            cancelled: ptr::null(),
        };
        let mut dec = VideoDecoded::default();
        let mut err: *const c_char = ptr::null();
        let v_ok = video_decode_mp4_bounded(
            mp4.as_ptr().cast::<c_void>(),
            mp4.len(),
            VIDEO_TEST_FPS,
            VIDEO_TEST_SR,
            &raw const tiny_timeout,
            &raw mut dec,
            &raw mut err,
        );
        assert!(
            (v_ok == 0 && !err.is_null() && c_err_string(err).contains("timed out")) || v_ok == 1,
            "video track discovery respects tiny deadline cleanly"
        );
        video_decoded_free(&raw mut dec);

        let mut samples: c_int = 0;
        err = ptr::null();
        let a_got = audio_decode_pcm_with_timeout(
            mp4.as_ptr().cast::<c_void>(),
            mp4.len(),
            VIDEO_TEST_SR,
            1e-9,
            ptr::null(),
            &raw mut samples,
            &raw mut err,
        );
        assert!(
            !a_got.is_null() || (!err.is_null() && c_err_string(err).contains("timed out")),
            "audio track discovery respects tiny deadline cleanly"
        );
        libc::free(a_got.cast::<c_void>());
    }

    // Isolate `shutdown_request()` in a child process so global shutdown state stays unset.
    let output = spawn_subcase("core_ops::gpu_video", "video_shutdown");
    assert!(
        output.status.success(),
        "video shutdown subcase failed (status={:?}, stderr={})",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr),
    );
}

/// Tests native macOS H.264/AAC MP4 encoding, decoding, bounded resizing, shrinking, and cancellation.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_video() {
    if let Ok(subcase) = std::env::var(SUBCASE_ENV) {
        if subcase == "video_shutdown" {
            check_media_decode_shutdown_child();
        }
        return;
    }
    check_mp4_av_roundtrip();
    check_mp4_video_only_and_corrupt();
    check_mp4_encode_failure_returns_promptly();
    check_mp4_bounded_decode_and_resize();
    check_mp4_decode_shrinks_buffer_capacity();
    check_media_decode_aborts_on_timeout_and_shutdown();
}
