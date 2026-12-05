//! LFM3 and LFM3-VL Metal GPU kernel integration tests.
//!
//! Ports the 4 LFM3 tests from `tests/gpu/`: `lfm3_projector`, `lfm3_rows`,
//! `lfm3_attention`, and `lfm3_vision`.

use core::f64::consts::SQRT_2;
use core::ffi::{CStr, c_void};
use core::mem::size_of;
use core::ptr;

use eremite_core::gpu::{
    Buf, Gpu, gpu_alloc, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes, gpu_find_kernel,
    gpu_free, gpu_new, gpu_run_kernel, gpu_select_kernel, gpu_sync,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{
    Memory, MemorySlot, memory_free, memory_new, memory_set_limit, memory_shared,
};

/// Memory limit in bytes configured for each LFM3 kernel test (1 GiB).
const TEST_MEMORY_LIMIT: u64 = 1u64 << 30;
/// Initial xorshift64 seed matching the LFM3 C tests.
const DEFAULT_SEED: u64 = 88_172_645_463_325_252;
/// Exact `2^-53` scale factor turning 53-bit integers into `[0, 1)`.
const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
/// One BF16 mantissa rounding step (`2^-8`) tolerated for head normalization and RoPE.
const ONE_BF16_STEP: f64 = 1.0 / 256.0;

unsafe extern "C" {
    /// C math library error function matching `<math.h>` `erf`.
    fn erf(x: f64) -> f64;
}

/// Deterministic xorshift64 generator producing `f32` values in `[-1, 1)`.
struct Rng {
    /// Current non-zero xorshift64 state.
    state: u64,
}

impl Rng {
    /// Creates a generator initialized with `DEFAULT_SEED`.
    const fn new() -> Self {
        Self {
            state: DEFAULT_SEED,
        }
    }

    /// Returns the next pseudo-random `f32` value in `[-1, 1)`.
    fn next_f32(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (((self.state >> 11) as f64) * INV_2_53 * 2.0 - 1.0) as f32
    }
}

/// Paired `Memory`, shared `MemorySlot`, and compiled `Gpu` handle for one test.
struct GpuEnv {
    /// Owning memory controller with `TEST_MEMORY_LIMIT`.
    memory: *mut Memory,
    /// Shared slot counting test allocations.
    slot: *mut MemorySlot,
    /// Compiled Metal kernel library handle.
    gpu: *mut Gpu,
}

impl GpuEnv {
    /// Allocates a 1 GiB-capped `Memory` and compiles the embedded kernel library.
    unsafe fn open() -> Self {
        // SAFETY: `kernel_library_source` returns a static UTF-8 Metal source pointer and length.
        unsafe {
            let memory = memory_new();
            memory_set_limit(memory, TEST_MEMORY_LIMIT);
            let slot = memory_shared(memory);
            let mut length: usize = 0;
            let source = kernel_library_source(&raw mut length);
            let gpu = gpu_new(source, length);
            Self { memory, slot, gpu }
        }
    }

    /// Allocates a Metal buffer of `bytes` bytes in the shared slot.
    unsafe fn alloc_bytes(&self, bytes: usize) -> Buf {
        // SAFETY: `self.gpu` and `self.slot` stay live for `&self`.
        unsafe { gpu_alloc(self.gpu, self.slot, bytes) }
    }

    /// Allocates a Metal buffer holding `count` `f32` values.
    unsafe fn alloc_floats(&self, count: usize) -> Buf {
        // SAFETY: Forwards to `alloc_bytes` with exact `f32` byte size.
        unsafe { self.alloc_bytes(count * size_of::<f32>()) }
    }

    /// Releases the underlying `Memory` controller after all test buffers are freed.
    unsafe fn close(self) {
        // SAFETY: Caller has freed every GPU buffer counted in `self.memory`.
        unsafe { memory_free(self.memory) };
    }
}

/// Decodes a raw IEEE-754 BF16 bit pattern to `f32`.
const fn bf16_value(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Rounds `value` to the nearest BF16 bit pattern with ties to even.
const fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1) >> 16) as u16
}

/// Rounds `n` up to the next multiple of `unit`.
const fn round_up(n: usize, unit: usize) -> usize {
    n.div_ceil(unit) * unit
}

/// Returns `max(|got - want|) / max(|want|)` across matching slices.
fn relative_difference(got: &[f32], want: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    let mut scale = 0.0_f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        worst = worst.max((f64::from(g) - w).abs());
        scale = scale.max(w.abs());
    }
    worst / scale
}

/// Frees every GPU buffer in `buffers`.
unsafe fn free_all(buffers: &mut [Buf]) {
    for buf in buffers {
        // SAFETY: Each slot owns a valid Metal buffer from the test environment.
        unsafe { gpu_free(buf) };
    }
}

/// Parameter struct passed to `lfm3_layer_norm`, `lfm3_norm`, and `lfm3_norm_add`.
#[repr(C)]
#[allow(dead_code)]
struct NormParams {
    /// Row width in elements.
    n: u32,
    /// Variance stabilization epsilon.
    eps: f32,
}

/// Exact Gaussian error linear unit using libm `erf`.
fn gelu_erf(z: f64) -> f64 {
    // SAFETY: `erf` is a pure scalar math function.
    z * (1.0 + unsafe { erf(z / SQRT_2) }) / 2.0
}

/// Identity function used to check plain bias addition.
const fn identity_f64(z: f64) -> f64 {
    z
}

/// Tests LFM3-VL projector kernels: `lfm3_layer_norm`, `lfm3_bias_gelu`, and `lfm3_add_bias`.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_lfm3_projector() {
    /// Vision tower width in elements.
    const WIDTH: usize = 1024;
    /// Rows evaluated per projector check.
    const ROWS: usize = 5;
    /// Threadgroup size matching the projector kernels.
    const NORM_THREADS: u32 = 256;

    /// Runs a bias kernel across `ROWS * WIDTH` values and returns max absolute error.
    unsafe fn check_bias(env: &GpuEnv, rng: &mut Rng, name: &CStr, want: fn(f64) -> f64) -> f64 {
        // SAFETY: Buffers and command buffer belong to live `env.gpu` and are freed after sync.
        unsafe {
            let x = env.alloc_floats(ROWS * WIDTH);
            let b = env.alloc_floats(WIDTH);
            let mut input = vec![0.0_f32; ROWS * WIDTH];
            {
                let xs = core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), ROWS * WIDTH);
                let bs = core::slice::from_raw_parts_mut(b.ptr.cast::<f32>(), WIDTH);
                for (dst_in, dst_x) in input.iter_mut().zip(xs.iter_mut()) {
                    let v = 5.0 * rng.next_f32();
                    *dst_in = v;
                    *dst_x = v;
                }
                for dst_b in bs.iter_mut() {
                    *dst_b = rng.next_f32();
                }
            }
            let n = WIDTH as u32;
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(&raw mut c, gpu_find_kernel(env.gpu, name.as_ptr()));
            gpu_bind_buffer(&raw mut c, 0, &raw const x, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const b, 0);
            gpu_copy_bytes(
                &raw mut c,
                2,
                (&raw const n).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut c,
                ((ROWS * WIDTH) as u32) / NORM_THREADS,
                1,
                1,
                NORM_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let out = core::slice::from_raw_parts(x.ptr.cast::<f32>(), ROWS * WIDTH);
            let bias = core::slice::from_raw_parts(b.ptr.cast::<f32>(), WIDTH);
            let mut worst = 0.0_f64;
            for (i, (&got, &orig)) in out.iter().zip(input.iter()).enumerate() {
                let expected = want(f64::from(orig) + f64::from(bias[i % WIDTH]));
                worst = worst.max((f64::from(got) - expected).abs());
            }
            free_all(&mut [x, b]);
            worst
        }
    }

    // SAFETY: All GPU buffers are freed before `env.close()`.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new();

        let x = env.alloc_floats(ROWS * WIDTH);
        let w = env.alloc_floats(WIDTH);
        let b = env.alloc_floats(WIDTH);
        let y = env.alloc_floats(ROWS * WIDTH);
        {
            let xs = core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), ROWS * WIDTH);
            let ws = core::slice::from_raw_parts_mut(w.ptr.cast::<f32>(), WIDTH);
            let bs = core::slice::from_raw_parts_mut(b.ptr.cast::<f32>(), WIDTH);
            for v in xs.iter_mut() {
                *v = 4.0 * rng.next_f32() + 1.0;
            }
            for (wv, bv) in ws.iter_mut().zip(bs.iter_mut()) {
                *wv = 1.0 + rng.next_f32() / 2.0;
                *bv = rng.next_f32();
            }
        }
        let params = NormParams {
            n: WIDTH as u32,
            eps: 1e-6_f32,
        };
        let mut c = gpu_begin(env.gpu);
        gpu_select_kernel(
            &raw mut c,
            gpu_find_kernel(env.gpu, c"lfm3_layer_norm".as_ptr()),
        );
        gpu_bind_buffer(&raw mut c, 0, &raw const x, 0);
        gpu_bind_buffer(&raw mut c, 1, &raw const w, 0);
        gpu_bind_buffer(&raw mut c, 2, &raw const b, 0);
        gpu_bind_buffer(&raw mut c, 3, &raw const y, 0);
        gpu_copy_bytes(
            &raw mut c,
            4,
            (&raw const params).cast::<c_void>(),
            size_of::<NormParams>(),
        );
        gpu_run_kernel(&raw mut c, ROWS as u32, 1, 1, NORM_THREADS, 1, 1);
        gpu_commit(&raw mut c);
        gpu_sync(env.gpu);

        let xs_ref = core::slice::from_raw_parts(x.ptr.cast::<f32>(), ROWS * WIDTH);
        let ws_ref = core::slice::from_raw_parts(w.ptr.cast::<f32>(), WIDTH);
        let bs_ref = core::slice::from_raw_parts(b.ptr.cast::<f32>(), WIDTH);
        let ys_ref = core::slice::from_raw_parts(y.ptr.cast::<f32>(), ROWS * WIDTH);
        let mut worst = 0.0_f64;
        for r in 0..ROWS {
            let row = &xs_ref[r * WIDTH..(r + 1) * WIDTH];
            let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (WIDTH as f64);
            let var: f64 = row
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / (WIDTH as f64);
            let denom = (var + 1e-6_f64).sqrt();
            for i in 0..WIDTH {
                let want = f64::from(ws_ref[i]) * (f64::from(row[i]) - mean) / denom
                    + f64::from(bs_ref[i]);
                worst = worst.max((f64::from(ys_ref[r * WIDTH + i]) - want).abs());
            }
        }
        assert!(
            worst < 1e-5,
            "LayerNorm centers each row, scales it to unit variance, then applies its weights and bias (worst={worst:.3e})"
        );
        free_all(&mut [x, w, b, y]);

        let gelu_err = check_bias(&env, &mut rng, c"lfm3_bias_gelu", gelu_erf);
        assert!(
            gelu_err < 2e-6,
            "GELU with erf, of each value plus its column's bias (worst={gelu_err:.3e})"
        );
        let add_err = check_bias(&env, &mut rng, c"lfm3_add_bias", identity_f64);
        assert!(
            add_err < 1e-6,
            "each value plus its column's bias (worst={add_err:.3e})"
        );
        env.close();
    }
}

/// Parameter struct passed to `lfm3_conv`.
#[repr(C)]
#[allow(dead_code)]
struct RowConvParams {
    /// Channel width of each row.
    dim: u32,
    /// Short-convolution filter width.
    width: u32,
    /// Number of context rows stored before the first output row.
    before: u32,
}

/// Tests LFM3 row kernels: `lfm3_embed`, `lfm3_norm`, `lfm3_norm_add`, `lfm3_copy`, `lfm3_conv`, and `lfm3_swiglu`.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_lfm3_rows() {
    /// Row width used for RMSNorm checks.
    const ROW: usize = 2048;
    /// Channel count used for short-convolution checks.
    const CHANNELS: usize = 512;
    /// Threadgroup size matching LFM3 row kernels.
    const THREADS: u32 = 256;
    /// Short-convolution filter width.
    const WIDTH: usize = 7;
    /// Maximum context rows preceding a row (`WIDTH - 1`).
    const BEFORE: usize = WIDTH - 1;

    /// Fills `count` `f32` elements of `buf` with deterministic random values.
    unsafe fn fill_random(buf: &Buf, count: usize, rng: &mut Rng) {
        // SAFETY: Caller ensures `buf` holds at least `count` `f32` elements.
        let slice = unsafe { core::slice::from_raw_parts_mut(buf.ptr.cast::<f32>(), count) };
        for v in slice {
            *v = rng.next_f32();
        }
    }

    /// Runs `lfm3_conv` on `rows` rows preceded by `before` rows of `bcx` and checks against CPU.
    unsafe fn check_conv(env: &GpuEnv, rng: &mut Rng, rows: usize, before: usize, what: &str) {
        let stored = rows + before;
        // SAFETY: All buffers live until freed after `gpu_sync`.
        unsafe {
            let bcx = env.alloc_floats(stored * 3 * CHANNELS);
            let w = env.alloc_floats(CHANNELS * WIDTH);
            let y = env.alloc_floats(rows * CHANNELS);
            fill_random(&bcx, stored * 3 * CHANNELS, rng);
            fill_random(&w, CHANNELS * WIDTH, rng);

            let input = core::slice::from_raw_parts(bcx.ptr.cast::<f32>(), stored * 3 * CHANNELS);
            let filter = core::slice::from_raw_parts(w.ptr.cast::<f32>(), CHANNELS * WIDTH);
            let mut want = vec![0.0_f64; rows * CHANNELS];
            for t in 0..rows {
                for ch in 0..CHANNELS {
                    let mut sum = 0.0_f64;
                    for j in 0..WIDTH {
                        let r = (t + before + j) as isize - (BEFORE as isize);
                        if r < 0 {
                            continue;
                        }
                        let ru = r as usize;
                        sum += f64::from(filter[ch * WIDTH + j])
                            * (f64::from(input[(ru * 3) * CHANNELS + ch])
                                * f64::from(input[(ru * 3 + 2) * CHANNELS + ch]));
                    }
                    want[t * CHANNELS + ch] =
                        f64::from(input[((t + before) * 3 + 1) * CHANNELS + ch]) * sum;
                }
            }

            let params = RowConvParams {
                dim: CHANNELS as u32,
                width: WIDTH as u32,
                before: before as u32,
            };
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(&raw mut c, gpu_find_kernel(env.gpu, c"lfm3_conv".as_ptr()));
            gpu_bind_buffer(&raw mut c, 0, &raw const bcx, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const w, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const y, 0);
            gpu_copy_bytes(
                &raw mut c,
                3,
                (&raw const params).cast::<c_void>(),
                size_of::<RowConvParams>(),
            );
            gpu_run_kernel(
                &raw mut c,
                (CHANNELS as u32) / THREADS,
                rows as u32,
                1,
                THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let got = core::slice::from_raw_parts(y.ptr.cast::<f32>(), rows * CHANNELS);
            let diff = relative_difference(got, &want);
            assert!(diff < 1e-6, "{what} (rel_diff={diff:.3e})");
            free_all(&mut [bcx, w, y]);
        }
    }

    // SAFETY: All GPU buffers are freed before `env.close()`.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new();

        // Embedding check.
        {
            /// Vocabulary size of the synthetic embedding table.
            const VOCAB: usize = 10;
            /// Embedding vector dimension.
            const DIM: usize = 256;
            /// Number of lookup rows including a negative sentinel id.
            const ROWS: usize = 4;

            let table = env.alloc_bytes(VOCAB * DIM * 2);
            let ids = env.alloc_bytes(ROWS * 4);
            let x = env.alloc_floats(ROWS * DIM);
            let table_u16 = core::slice::from_raw_parts_mut(table.ptr.cast::<u16>(), VOCAB * DIM);
            for slot in table_u16.iter_mut() {
                *slot = (rng.next_f32().to_bits() >> 16) as u16;
            }
            let chosen: [i32; ROWS] = [3, -1, 7, 0];
            core::slice::from_raw_parts_mut(ids.ptr.cast::<i32>(), ROWS).copy_from_slice(&chosen);
            core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), ROWS * DIM).fill(42.0);
            let dim = DIM as u32;
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(&raw mut c, gpu_find_kernel(env.gpu, c"lfm3_embed".as_ptr()));
            gpu_bind_buffer(&raw mut c, 0, &raw const table, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const ids, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const x, 0);
            gpu_copy_bytes(
                &raw mut c,
                3,
                (&raw const dim).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut c,
                (DIM as u32) / THREADS,
                ROWS as u32,
                1,
                THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let table_ref = core::slice::from_raw_parts(table.ptr.cast::<u16>(), VOCAB * DIM);
            let x_ref = core::slice::from_raw_parts(x.ptr.cast::<f32>(), ROWS * DIM);
            let mut same = true;
            for (r, &id) in chosen.iter().enumerate() {
                for d in 0..DIM {
                    let got = x_ref[r * DIM + d];
                    let want = if id < 0 {
                        42.0
                    } else {
                        bf16_value(table_ref[(id as usize) * DIM + d])
                    };
                    same &= got == want;
                }
            }
            assert!(
                same,
                "each row gets its token's BF16 row as FP32, and a row with a negative id keeps its values"
            );
            free_all(&mut [table, ids, x]);
        }

        // RMSNorm and sandwich residual check.
        {
            /// Number of rows normed together.
            const ROWS: usize = 3;
            let x = env.alloc_floats(ROWS * ROW);
            let w = env.alloc_floats(ROW);
            let y = env.alloc_floats(ROWS * ROW);
            let sum = env.alloc_floats(ROWS * ROW);
            fill_random(&x, ROWS * ROW, &mut rng);
            fill_random(&w, ROW, &mut rng);
            fill_random(&sum, ROWS * ROW, &mut rng);

            let xs = core::slice::from_raw_parts(x.ptr.cast::<f32>(), ROWS * ROW);
            let ws = core::slice::from_raw_parts(w.ptr.cast::<f32>(), ROW);
            let sums = core::slice::from_raw_parts(sum.ptr.cast::<f32>(), ROWS * ROW);
            let mut want = vec![0.0_f64; ROWS * ROW];
            let mut added = vec![0.0_f64; ROWS * ROW];
            let eps = 1e-5_f32;
            for r in 0..ROWS {
                let row = &xs[r * ROW..(r + 1) * ROW];
                let squares: f64 = row
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v);
                        d * d
                    })
                    .sum();
                let scale = 1.0 / (squares / (ROW as f64) + f64::from(eps)).sqrt();
                for i in 0..ROW {
                    let normed = f64::from(ws[i]) * (f64::from(row[i]) * scale);
                    want[r * ROW + i] = normed;
                    added[r * ROW + i] = f64::from(sums[r * ROW + i]) + normed;
                }
            }

            let params = NormParams { n: ROW as u32, eps };
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(&raw mut c, gpu_find_kernel(env.gpu, c"lfm3_norm".as_ptr()));
            gpu_bind_buffer(&raw mut c, 0, &raw const x, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const w, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const y, 0);
            gpu_copy_bytes(
                &raw mut c,
                3,
                (&raw const params).cast::<c_void>(),
                size_of::<NormParams>(),
            );
            gpu_run_kernel(&raw mut c, ROWS as u32, 1, 1, THREADS, 1, 1);
            gpu_select_kernel(
                &raw mut c,
                gpu_find_kernel(env.gpu, c"lfm3_norm_add".as_ptr()),
            );
            gpu_bind_buffer(&raw mut c, 0, &raw const sum, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const x, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const w, 0);
            gpu_copy_bytes(
                &raw mut c,
                3,
                (&raw const params).cast::<c_void>(),
                size_of::<NormParams>(),
            );
            gpu_run_kernel(&raw mut c, ROWS as u32, 1, 1, THREADS, 1, 1);
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let y_got = core::slice::from_raw_parts(y.ptr.cast::<f32>(), ROWS * ROW);
            let sum_got = core::slice::from_raw_parts(sum.ptr.cast::<f32>(), ROWS * ROW);
            assert!(
                relative_difference(y_got, &want) < 1e-6,
                "RMSNorm with weights matches the CPU"
            );
            assert!(
                relative_difference(sum_got, &added) < 1e-6,
                "the sandwich norm's residual adds the normed rows"
            );
            free_all(&mut [x, w, y, sum]);
        }

        // Exact copy check with trailing guard element.
        {
            /// Number of `f32` elements copied.
            const COUNT: usize = 1000;
            let x = env.alloc_floats(COUNT);
            let y = env.alloc_floats(COUNT + 1);
            fill_random(&x, COUNT, &mut rng);
            *y.ptr.cast::<f32>().add(COUNT) = 42.0;
            let count = COUNT as u32;
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(&raw mut c, gpu_find_kernel(env.gpu, c"lfm3_copy".as_ptr()));
            gpu_bind_buffer(&raw mut c, 0, &raw const x, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const y, 0);
            gpu_copy_bytes(
                &raw mut c,
                2,
                (&raw const count).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut c,
                (COUNT as u32).div_ceil(THREADS),
                1,
                1,
                THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let x_bytes = core::slice::from_raw_parts(x.ptr, COUNT * 4);
            let y_bytes = core::slice::from_raw_parts(y.ptr, COUNT * 4);
            assert!(
                x_bytes == y_bytes && *y.ptr.cast::<f32>().add(COUNT) == 42.0,
                "the copy writes its count of floats and nothing after them"
            );
            free_all(&mut [x, y]);
        }

        check_conv(
            &env,
            &mut rng,
            10,
            BEFORE,
            "the convolution of a block after the sequence's start reads the 6 rows before it",
        );
        check_conv(
            &env,
            &mut rng,
            10,
            2,
            "the convolution of a block 2 rows after the start counts the rows before the start as zero",
        );
        check_conv(
            &env,
            &mut rng,
            10,
            0,
            "the convolution of the first block counts the rows before it as zero",
        );

        // SwiGLU activation check.
        {
            /// Number of elements evaluated by `lfm3_swiglu`.
            const COUNT: usize = 4096;
            let g = env.alloc_floats(COUNT);
            let u = env.alloc_floats(COUNT);
            let y = env.alloc_floats(COUNT);
            fill_random(&g, COUNT, &mut rng);
            fill_random(&u, COUNT, &mut rng);

            let gs = core::slice::from_raw_parts_mut(g.ptr.cast::<f32>(), COUNT);
            let us = core::slice::from_raw_parts(u.ptr.cast::<f32>(), COUNT);
            let mut want = vec![0.0_f64; COUNT];
            for i in 0..COUNT {
                let a = f64::from(gs[i]) * 8.0;
                gs[i] = a as f32;
                want[i] = a / (1.0 + (-a).exp()) * f64::from(us[i]);
            }
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(
                &raw mut c,
                gpu_find_kernel(env.gpu, c"lfm3_swiglu".as_ptr()),
            );
            gpu_bind_buffer(&raw mut c, 0, &raw const g, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const u, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const y, 0);
            gpu_run_kernel(&raw mut c, (COUNT as u32) / THREADS, 1, 1, THREADS, 1, 1);
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let got = core::slice::from_raw_parts(y.ptr.cast::<f32>(), COUNT);
            assert!(
                relative_difference(got, &want) < 1e-6,
                "the feed-forward's activation is silu(g) u"
            );
            free_all(&mut [g, u, y]);
        }

        env.close();
    }
}

/// Parameter struct passed to `lfm3_heads`.
#[repr(C)]
#[allow(dead_code)]
struct TextHeadsParams {
    /// Block row count.
    rows: u32,
    /// Starting sequence position of the block.
    first: u32,
    /// Padded row stride per head in `qh`, `kh`, and `vh`.
    padded: u32,
    /// Number of head dimension pairs rotated by RoPE.
    rotated: u32,
    /// RMSNorm stabilization epsilon.
    eps: f32,
}

/// Parameter struct passed to `lfm3_attend`.
#[repr(C)]
#[allow(dead_code)]
struct TextAttendParams {
    /// Total sequence row count.
    rows: u32,
    /// First query row index processed by this block.
    first: u32,
    /// Number of query rows processed by this block.
    block_rows: u32,
    /// Padded row stride per head.
    padded: u32,
    /// Leading state row count visible to all questions.
    state: u32,
    /// Sliding window width, or `0` for the question-group mask.
    window: u32,
}

/// Sequence mask geometry for `lfm3_attend` tests.
struct AttendLayout {
    /// Total sequence rows.
    rows: usize,
    /// Leading state rows visible across all groups.
    state: usize,
    /// Active question count (`<= 4`).
    questions: usize,
    /// Sliding window width, or `0` for question-group visibility.
    window: usize,
    /// Exclusive ending row index of each question group.
    ends: [usize; 4],
}

impl AttendLayout {
    /// Returns whether query row `q` is permitted to attend to key row `k`.
    fn sees(&self, group_of: &[usize], q: usize, k: usize) -> bool {
        if self.window != 0 {
            return k <= q && k + self.window > q;
        }
        group_of[q] == 0 || group_of[k] == 0 || group_of[q] == group_of[k]
    }
}

/// Tests LFM3 attention kernels (`lfm3_heads` and `lfm3_attend`) on question-group and sliding masks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_lfm3_attention() {
    /// Per-head feature dimension.
    const HEAD_DIM: usize = 128;
    /// Number of rotary pairs per head.
    const PAIRS: usize = HEAD_DIM / 2;
    /// Query head count.
    const QUERY_HEADS: usize = 16;
    /// Key/value head count.
    const KEY_HEADS: usize = 4;
    /// Query heads sharing each key/value head.
    const SHARING: usize = QUERY_HEADS / KEY_HEADS;
    /// Tile height in rows used by `lfm3_attend`.
    const TILE_ROWS: usize = 64;
    /// Threadgroup size used by `lfm3_attend`.
    const THREADS: u32 = 128;
    /// Maximum question slots in the span buffer.
    const MOST_QUESTIONS: usize = 4;

    /// Verifies `lfm3_heads` norms, RoPE on `rotated` pairs, BF16 value copy, and prefix preservation.
    unsafe fn check_heads(env: &GpuEnv, rng: &mut Rng, rotated: usize, what: &str) {
        /// Rows in the block.
        const ROWS: usize = 5;
        /// Starting row offset inside the padded head buffer.
        const FIRST: usize = 3;
        /// Padded row capacity per head.
        const PADDED: usize = 128;

        // SAFETY: All GPU buffers are freed before returning.
        unsafe {
            let q = env.alloc_floats(ROWS * QUERY_HEADS * HEAD_DIM);
            let k = env.alloc_floats(ROWS * KEY_HEADS * HEAD_DIM);
            let v = env.alloc_floats(ROWS * KEY_HEADS * HEAD_DIM);
            let norms = env.alloc_floats(2 * HEAD_DIM);
            let inv_freq = env.alloc_floats(PAIRS);
            let qh = env.alloc_bytes(QUERY_HEADS * PADDED * HEAD_DIM * 2);
            let kh = env.alloc_bytes(KEY_HEADS * PADDED * HEAD_DIM * 2);
            let vh = env.alloc_bytes(KEY_HEADS * PADDED * HEAD_DIM * 2);

            {
                let qs = core::slice::from_raw_parts_mut(
                    q.ptr.cast::<f32>(),
                    ROWS * QUERY_HEADS * HEAD_DIM,
                );
                let ks = core::slice::from_raw_parts_mut(
                    k.ptr.cast::<f32>(),
                    ROWS * KEY_HEADS * HEAD_DIM,
                );
                let vs = core::slice::from_raw_parts_mut(
                    v.ptr.cast::<f32>(),
                    ROWS * KEY_HEADS * HEAD_DIM,
                );
                let w = core::slice::from_raw_parts_mut(norms.ptr.cast::<f32>(), 2 * HEAD_DIM);
                let freq = core::slice::from_raw_parts_mut(inv_freq.ptr.cast::<f32>(), PAIRS);
                for slot in qs.iter_mut() {
                    *slot = 3.0 * rng.next_f32();
                }
                for (k_slot, v_slot) in ks.iter_mut().zip(vs.iter_mut()) {
                    *k_slot = 3.0 * rng.next_f32();
                    *v_slot = rng.next_f32();
                }
                for slot in w.iter_mut() {
                    *slot = 1.0 + rng.next_f32() / 2.0;
                }
                for (i, slot) in freq.iter_mut().enumerate() {
                    *slot = 1.0_f32 / (1e6_f32).powf(((2 * i) as f32) / (HEAD_DIM as f32));
                }
            }
            ptr::write_bytes(qh.ptr, 0xff, qh.size);
            ptr::write_bytes(kh.ptr, 0xff, kh.size);

            let params = TextHeadsParams {
                rows: ROWS as u32,
                first: FIRST as u32,
                padded: PADDED as u32,
                rotated: rotated as u32,
                eps: 1e-5_f32,
            };
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(&raw mut c, gpu_find_kernel(env.gpu, c"lfm3_heads".as_ptr()));
            gpu_bind_buffer(&raw mut c, 0, &raw const q, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const k, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const v, 0);
            gpu_bind_buffer(&raw mut c, 3, &raw const norms, 0);
            gpu_bind_buffer(&raw mut c, 4, &raw const norms, HEAD_DIM * 4);
            gpu_bind_buffer(&raw mut c, 5, &raw const inv_freq, 0);
            gpu_bind_buffer(&raw mut c, 6, &raw const qh, 0);
            gpu_bind_buffer(&raw mut c, 7, &raw const kh, 0);
            gpu_bind_buffer(&raw mut c, 8, &raw const vh, 0);
            gpu_copy_bytes(
                &raw mut c,
                9,
                (&raw const params).cast::<c_void>(),
                size_of::<TextHeadsParams>(),
            );
            gpu_run_kernel(
                &raw mut c,
                (QUERY_HEADS + 2 * KEY_HEADS) as u32,
                ROWS as u32,
                1,
                PAIRS as u32,
                1,
                1,
            );
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let qs =
                core::slice::from_raw_parts(q.ptr.cast::<f32>(), ROWS * QUERY_HEADS * HEAD_DIM);
            let ks = core::slice::from_raw_parts(k.ptr.cast::<f32>(), ROWS * KEY_HEADS * HEAD_DIM);
            let vs = core::slice::from_raw_parts(v.ptr.cast::<f32>(), ROWS * KEY_HEADS * HEAD_DIM);
            let w = core::slice::from_raw_parts(norms.ptr.cast::<f32>(), 2 * HEAD_DIM);
            let freq = core::slice::from_raw_parts(inv_freq.ptr.cast::<f32>(), PAIRS);
            let qh_u16 =
                core::slice::from_raw_parts(qh.ptr.cast::<u16>(), QUERY_HEADS * PADDED * HEAD_DIM);
            let kh_u16 =
                core::slice::from_raw_parts(kh.ptr.cast::<u16>(), KEY_HEADS * PADDED * HEAD_DIM);
            let vh_u16 =
                core::slice::from_raw_parts(vh.ptr.cast::<u16>(), KEY_HEADS * PADDED * HEAD_DIM);
            let mut worst = 0.0_f64;
            for r in 0..ROWS {
                for h in 0..(QUERY_HEADS + KEY_HEADS) {
                    let is_query = h < QUERY_HEADS;
                    let head = if is_query { h } else { h - QUERY_HEADS };
                    let src = if is_query {
                        let base = (r * QUERY_HEADS + head) * HEAD_DIM;
                        &qs[base..base + HEAD_DIM]
                    } else {
                        let base = (r * KEY_HEADS + head) * HEAD_DIM;
                        &ks[base..base + HEAD_DIM]
                    };
                    let weight = if is_query {
                        &w[..HEAD_DIM]
                    } else {
                        &w[HEAD_DIM..]
                    };
                    let dst_base = (head * PADDED + FIRST + r) * HEAD_DIM;
                    let got = if is_query {
                        &qh_u16[dst_base..dst_base + HEAD_DIM]
                    } else {
                        &kh_u16[dst_base..dst_base + HEAD_DIM]
                    };
                    let squares: f64 = src
                        .iter()
                        .map(|&val| {
                            let d = f64::from(val);
                            d * d
                        })
                        .sum();
                    let scale = (1.0 / (squares / (HEAD_DIM as f64) + 1e-5_f64).sqrt()) as f32;
                    for i in 0..PAIRS {
                        let mut a = weight[i] * (src[i] * scale);
                        let mut b = weight[i + PAIRS] * (src[i + PAIRS] * scale);
                        if i < rotated {
                            let angle = ((FIRST + r) as f32) * freq[i];
                            let turned = a * angle.cos() - b * angle.sin();
                            b = b * angle.cos() + a * angle.sin();
                            a = turned;
                        }
                        let want_pair = [a, b];
                        let have_pair = [bf16_value(got[i]), bf16_value(got[i + PAIRS])];
                        for j in 0..2 {
                            let rel = (f64::from(have_pair[j]) - f64::from(want_pair[j])).abs()
                                / f64::from(want_pair[j]).abs();
                            worst = worst.max(rel);
                        }
                    }
                }
            }
            let mut values_copied = true;
            for r in 0..ROWS {
                for h in 0..KEY_HEADS {
                    for i in 0..HEAD_DIM {
                        let got = vh_u16[(h * PADDED + FIRST + r) * HEAD_DIM + i];
                        let want = bf16_bits(vs[(r * KEY_HEADS + h) * HEAD_DIM + i]);
                        values_copied &= got == want;
                    }
                }
            }
            let others_kept = qh_u16[..FIRST * HEAD_DIM]
                .iter()
                .all(|&bits| bits == 0xffff);
            assert!(
                worst <= ONE_BF16_STEP && values_copied && others_kept,
                "{what} (worst={worst:.3e}, values_copied={values_copied}, others_kept={others_kept})"
            );
            free_all(&mut [q, k, v, norms, inv_freq, qh, kh, vh]);
        }
    }

    /// Runs `lfm3_attend` on `block_rows` rows starting at `first` and verifies every output against CPU.
    unsafe fn check_attention(
        env: &GpuEnv,
        rng: &mut Rng,
        layout: &AttendLayout,
        first: usize,
        block_rows: usize,
        what: &str,
    ) {
        let n = layout.rows;
        let padded = round_up(n, TILE_ROWS) + TILE_ROWS;
        // SAFETY: All GPU buffers are freed after `gpu_sync`.
        unsafe {
            let qh = env.alloc_bytes(QUERY_HEADS * padded * HEAD_DIM * 2);
            let kh = env.alloc_bytes(KEY_HEADS * padded * HEAD_DIM * 2);
            let vh = env.alloc_bytes(KEY_HEADS * padded * HEAD_DIM * 2);
            let gates = env.alloc_floats(block_rows * QUERY_HEADS);
            let groups = env.alloc_bytes(n * 4);
            let spans = env.alloc_bytes((MOST_QUESTIONS + 1) * 8);
            let out = env.alloc_floats(block_rows * QUERY_HEADS * HEAD_DIM);

            let mut group_of = vec![0usize; n];
            {
                let q = core::slice::from_raw_parts_mut(
                    qh.ptr.cast::<u16>(),
                    QUERY_HEADS * padded * HEAD_DIM,
                );
                let k = core::slice::from_raw_parts_mut(
                    kh.ptr.cast::<u16>(),
                    KEY_HEADS * padded * HEAD_DIM,
                );
                let v = core::slice::from_raw_parts_mut(
                    vh.ptr.cast::<u16>(),
                    KEY_HEADS * padded * HEAD_DIM,
                );
                for h in 0..QUERY_HEADS {
                    for r in 0..padded {
                        let base = (h * padded + r) * HEAD_DIM;
                        for slot in &mut q[base..base + HEAD_DIM] {
                            *slot = if r < n {
                                bf16_bits(3.0 * rng.next_f32())
                            } else {
                                0
                            };
                        }
                    }
                }
                for h in 0..KEY_HEADS {
                    for r in 0..padded {
                        for i in 0..HEAD_DIM {
                            let at = (h * padded + r) * HEAD_DIM + i;
                            k[at] = if r < n {
                                bf16_bits(3.0 * rng.next_f32())
                            } else {
                                0
                            };
                            v[at] = if r < n { bf16_bits(rng.next_f32()) } else { 0 };
                        }
                    }
                }

                let gate = core::slice::from_raw_parts_mut(
                    gates.ptr.cast::<f32>(),
                    block_rows * QUERY_HEADS,
                );
                for slot in gate.iter_mut() {
                    *slot = 3.0 * rng.next_f32();
                }

                let group = core::slice::from_raw_parts_mut(groups.ptr.cast::<u32>(), n);
                let span = core::slice::from_raw_parts_mut(
                    spans.ptr.cast::<u32>(),
                    (MOST_QUESTIONS + 1) * 2,
                );
                span[0] = 0;
                span[1] = layout.state as u32;
                let mut start = layout.state;
                for g in 0..layout.questions {
                    let end = layout.ends[g];
                    span[2 * g + 2] = start as u32;
                    span[2 * g + 3] = end as u32;
                    group_of[start..end].fill(g + 1);
                    start = end;
                }
                for (dst, &src) in group.iter_mut().zip(group_of.iter()) {
                    *dst = src as u32;
                }
            }

            let params = TextAttendParams {
                rows: n as u32,
                first: first as u32,
                block_rows: block_rows as u32,
                padded: padded as u32,
                state: layout.state as u32,
                window: layout.window as u32,
            };
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(
                &raw mut c,
                gpu_find_kernel(env.gpu, c"lfm3_attend".as_ptr()),
            );
            gpu_bind_buffer(&raw mut c, 0, &raw const qh, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const kh, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const vh, 0);
            gpu_bind_buffer(&raw mut c, 3, &raw const gates, 0);
            gpu_bind_buffer(&raw mut c, 4, &raw const groups, 0);
            gpu_bind_buffer(&raw mut c, 5, &raw const spans, 0);
            gpu_bind_buffer(&raw mut c, 6, &raw const out, 0);
            gpu_copy_bytes(
                &raw mut c,
                7,
                (&raw const params).cast::<c_void>(),
                size_of::<TextAttendParams>(),
            );
            gpu_run_kernel(
                &raw mut c,
                (block_rows.div_ceil(TILE_ROWS) * QUERY_HEADS) as u32,
                1,
                1,
                THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let q =
                core::slice::from_raw_parts(qh.ptr.cast::<u16>(), QUERY_HEADS * padded * HEAD_DIM);
            let k =
                core::slice::from_raw_parts(kh.ptr.cast::<u16>(), KEY_HEADS * padded * HEAD_DIM);
            let v =
                core::slice::from_raw_parts(vh.ptr.cast::<u16>(), KEY_HEADS * padded * HEAD_DIM);
            let gate =
                core::slice::from_raw_parts(gates.ptr.cast::<f32>(), block_rows * QUERY_HEADS);
            let o = core::slice::from_raw_parts(
                out.ptr.cast::<f32>(),
                block_rows * QUERY_HEADS * HEAD_DIM,
            );
            let mut weights = vec![0.0_f64; n];
            let inv_sqrt_d = 1.0 / (HEAD_DIM as f64).sqrt();
            let mut worst = 0.0_f64;
            for r in 0..block_rows {
                for h in 0..QUERY_HEADS {
                    let row = first + r;
                    let kv = h / SHARING;
                    let q_base = (h * padded + row) * HEAD_DIM;
                    let mut most = f64::NEG_INFINITY;
                    for (key, weight_slot) in weights.iter_mut().enumerate() {
                        *weight_slot = f64::NEG_INFINITY;
                        if !layout.sees(&group_of, row, key) {
                            continue;
                        }
                        let k_base = (kv * padded + key) * HEAD_DIM;
                        let mut score = 0.0_f64;
                        for i in 0..HEAD_DIM {
                            score += f64::from(bf16_value(q[q_base + i]))
                                * f64::from(bf16_value(k[k_base + i]));
                        }
                        let scaled = score * inv_sqrt_d;
                        *weight_slot = scaled;
                        most = most.max(scaled);
                    }
                    let mut sum = 0.0_f64;
                    for weight_slot in &mut weights {
                        let w = if *weight_slot == f64::NEG_INFINITY {
                            0.0
                        } else {
                            (*weight_slot - most).exp()
                        };
                        *weight_slot = w;
                        sum += w;
                    }
                    let opened = 1.0 / (1.0 + (-f64::from(gate[r * QUERY_HEADS + h])).exp());
                    let o_base = (r * QUERY_HEADS + h) * HEAD_DIM;
                    for i in 0..HEAD_DIM {
                        let mut value = 0.0_f64;
                        for (key, &w) in weights.iter().enumerate() {
                            if w != 0.0 {
                                value += w * f64::from(bf16_value(
                                    v[(kv * padded + key) * HEAD_DIM + i],
                                ));
                            }
                        }
                        let want = value / sum * opened;
                        worst = worst.max((f64::from(o[o_base + i]) - want).abs());
                    }
                }
            }
            assert!(worst < 4e-3, "{what} (worst={worst:.3e})");
            free_all(&mut [qh, kh, vh, gates, groups, spans, out]);
        }
    }

    // SAFETY: All GPU buffers are freed before `env.close()`.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new();

        check_heads(
            &env,
            &mut rng,
            PAIRS / 2,
            "the heads of a block after the sequence's start are normed and half of their pairs turned, as on a global layer; values are copied as BF16",
        );
        check_heads(
            &env,
            &mut rng,
            PAIRS,
            "all pairs turn, as on a sliding layer",
        );

        let questions = AttendLayout {
            rows: 200,
            state: 77,
            questions: 3,
            window: 0,
            ends: [90, 150, 200, 0],
        };
        check_attention(
            &env,
            &mut rng,
            &questions,
            0,
            200,
            "a state and three questions: the state sees every row, a question sees the state and itself",
        );
        check_attention(
            &env,
            &mut rng,
            &questions,
            100,
            100,
            "the same layout, for a block that starts inside a question",
        );

        let lone = AttendLayout {
            rows: 80,
            state: 50,
            questions: 1,
            window: 0,
            ends: [80, 0, 0, 0],
        };
        check_attention(
            &env,
            &mut rng,
            &lone,
            0,
            80,
            "a lone question: every row sees every row",
        );

        let sliding = AttendLayout {
            rows: 700,
            state: 0,
            questions: 1,
            window: 256,
            ends: [700, 0, 0, 0],
        };
        check_attention(
            &env,
            &mut rng,
            &sliding,
            0,
            700,
            "a sliding window: a row sees itself and the 255 rows before it",
        );
        check_attention(
            &env,
            &mut rng,
            &sliding,
            300,
            400,
            "a sliding window, for a block after the sequence's start",
        );
        env.close();
    }
}

/// Parameter struct passed to `lfm3_vision_conv`.
#[repr(C)]
#[allow(dead_code)]
struct VisionConvParams {
    /// Channel width per patch.
    dim: u32,
    /// Patch grid width in patches.
    grid_w: u32,
    /// Patch grid height in patches.
    grid_h: u32,
}

/// Parameter struct passed to `lfm3_vision_heads`.
#[repr(C)]
#[allow(dead_code)]
struct VisionHeadsParams {
    /// Patch row count.
    rows: u32,
    /// Padded row stride per head.
    padded: u32,
    /// Patch grid width in patches.
    grid_w: u32,
    /// RMSNorm stabilization epsilon.
    eps: f32,
}

/// Parameter struct passed to `lfm3_vision_attend`.
#[repr(C)]
#[allow(dead_code)]
struct VisionAttendParams {
    /// Patch row count.
    rows: u32,
    /// Padded row stride per head.
    padded: u32,
}

/// Tests LFM3-VL vision kernels: `lfm3_vision_conv`, `lfm3_vision_heads`, `lfm3_vision_attend`, and `lfm3_vision_add`.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_lfm3_vision() {
    /// Per-head feature dimension.
    const HEAD_DIM: usize = 64;
    /// Rotary pairs per vision head.
    const PAIRS: usize = HEAD_DIM / 2;
    /// Vision query head count.
    const QUERY_HEADS: usize = 16;
    /// Vision key/value head count.
    const KEY_HEADS: usize = 8;
    /// Query heads sharing each key/value head.
    const SHARING: usize = QUERY_HEADS / KEY_HEADS;
    /// Attention tile height in rows.
    const TILE_ROWS: usize = 64;
    /// Threadgroup size used by `lfm3_vision_attend`.
    const THREADS: u32 = 128;
    /// Side length of one merged patch square (`2 x 2`).
    const MERGE: usize = 2;
    /// Side length of the spatial convolution kernel (`3 x 3`).
    const FILTER: usize = 3;
    /// Rotary pairs rotated by patch row coordinate (remaining pairs use column).
    const ROW_PAIRS: usize = PAIRS / 2;

    /// Computes `(x, y, patch_at_xy)` mappings walking `2 x 2` patch squares in row-major order.
    fn walk_squares(grid_w: usize, grid_h: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let total = grid_w * grid_h;
        let mut xs = vec![0usize; total];
        let mut ys = vec![0usize; total];
        let mut patch = vec![0usize; total];
        let mut p = 0usize;
        for sy in 0..(grid_h / MERGE) {
            for sx in 0..(grid_w / MERGE) {
                for my in 0..MERGE {
                    for mx in 0..MERGE {
                        let px = sx * MERGE + mx;
                        let py = sy * MERGE + my;
                        xs[p] = px;
                        ys[p] = py;
                        patch[py * grid_w + px] = p;
                        p += 1;
                    }
                }
            }
        }
        (xs, ys, patch)
    }

    /// Runs `lfm3_vision_attend` on `n` patches and verifies every output against CPU.
    unsafe fn check_attention(env: &GpuEnv, rng: &mut Rng, n: usize, what: &str) {
        let padded = round_up(n, TILE_ROWS) + TILE_ROWS;
        // SAFETY: All GPU buffers are freed after `gpu_sync`.
        unsafe {
            let qh = env.alloc_bytes(QUERY_HEADS * padded * HEAD_DIM * 2);
            let kh = env.alloc_bytes(KEY_HEADS * padded * HEAD_DIM * 2);
            let vh = env.alloc_bytes(KEY_HEADS * padded * HEAD_DIM * 2);
            let out = env.alloc_floats(n * QUERY_HEADS * HEAD_DIM);

            {
                let q = core::slice::from_raw_parts_mut(
                    qh.ptr.cast::<u16>(),
                    QUERY_HEADS * padded * HEAD_DIM,
                );
                let k = core::slice::from_raw_parts_mut(
                    kh.ptr.cast::<u16>(),
                    KEY_HEADS * padded * HEAD_DIM,
                );
                let v = core::slice::from_raw_parts_mut(
                    vh.ptr.cast::<u16>(),
                    KEY_HEADS * padded * HEAD_DIM,
                );
                for h in 0..QUERY_HEADS {
                    for r in 0..padded {
                        let base = (h * padded + r) * HEAD_DIM;
                        for slot in &mut q[base..base + HEAD_DIM] {
                            *slot = if r < n {
                                bf16_bits(3.0 * rng.next_f32())
                            } else {
                                0
                            };
                        }
                    }
                }
                for h in 0..KEY_HEADS {
                    for r in 0..padded {
                        for i in 0..HEAD_DIM {
                            let at = (h * padded + r) * HEAD_DIM + i;
                            k[at] = if r < n {
                                bf16_bits(3.0 * rng.next_f32())
                            } else {
                                0
                            };
                            v[at] = if r < n { bf16_bits(rng.next_f32()) } else { 0 };
                        }
                    }
                }
            }

            let params = VisionAttendParams {
                rows: n as u32,
                padded: padded as u32,
            };
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(
                &raw mut c,
                gpu_find_kernel(env.gpu, c"lfm3_vision_attend".as_ptr()),
            );
            gpu_bind_buffer(&raw mut c, 0, &raw const qh, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const kh, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const vh, 0);
            gpu_bind_buffer(&raw mut c, 3, &raw const out, 0);
            gpu_copy_bytes(
                &raw mut c,
                4,
                (&raw const params).cast::<c_void>(),
                size_of::<VisionAttendParams>(),
            );
            gpu_run_kernel(
                &raw mut c,
                (n.div_ceil(TILE_ROWS) * QUERY_HEADS) as u32,
                1,
                1,
                THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let q =
                core::slice::from_raw_parts(qh.ptr.cast::<u16>(), QUERY_HEADS * padded * HEAD_DIM);
            let k =
                core::slice::from_raw_parts(kh.ptr.cast::<u16>(), KEY_HEADS * padded * HEAD_DIM);
            let v =
                core::slice::from_raw_parts(vh.ptr.cast::<u16>(), KEY_HEADS * padded * HEAD_DIM);
            let o = core::slice::from_raw_parts(out.ptr.cast::<f32>(), n * QUERY_HEADS * HEAD_DIM);
            let mut weights = vec![0.0_f64; n];
            let inv_sqrt_d = 1.0 / (HEAD_DIM as f64).sqrt();
            let mut worst = 0.0_f64;
            for r in 0..n {
                for h in 0..QUERY_HEADS {
                    let kv = h / SHARING;
                    let q_base = (h * padded + r) * HEAD_DIM;
                    let mut most = f64::NEG_INFINITY;
                    for (key, weight_slot) in weights.iter_mut().enumerate() {
                        let k_base = (kv * padded + key) * HEAD_DIM;
                        let mut score = 0.0_f64;
                        for i in 0..HEAD_DIM {
                            score += f64::from(bf16_value(q[q_base + i]))
                                * f64::from(bf16_value(k[k_base + i]));
                        }
                        let scaled = score * inv_sqrt_d;
                        *weight_slot = scaled;
                        most = most.max(scaled);
                    }
                    let mut sum = 0.0_f64;
                    for weight_slot in &mut weights {
                        let w = (*weight_slot - most).exp();
                        *weight_slot = w;
                        sum += w;
                    }
                    let o_base = (r * QUERY_HEADS + h) * HEAD_DIM;
                    for i in 0..HEAD_DIM {
                        let mut value = 0.0_f64;
                        for (key, &w) in weights.iter().enumerate() {
                            value +=
                                w * f64::from(bf16_value(v[(kv * padded + key) * HEAD_DIM + i]));
                        }
                        worst = worst.max((f64::from(o[o_base + i]) - value / sum).abs());
                    }
                }
            }
            assert!(worst < 4e-3, "{what} (worst={worst:.3e})");
            free_all(&mut [qh, kh, vh, out]);
        }
    }

    // SAFETY: All GPU buffers are freed before `env.close()`.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new();

        // Gated 3 x 3 spatial convolution check.
        {
            /// Grid width in patches.
            const GRID_W: usize = 8;
            /// Grid height in patches.
            const GRID_H: usize = 6;
            /// Total patch count.
            const PATCHES: usize = GRID_W * GRID_H;
            /// Channel count per patch.
            const DIM: usize = 32;

            let bcx = env.alloc_floats(PATCHES * 3 * DIM);
            let filter = env.alloc_floats(DIM * FILTER * FILTER);
            let out = env.alloc_floats(PATCHES * DIM);
            {
                let input =
                    core::slice::from_raw_parts_mut(bcx.ptr.cast::<f32>(), PATCHES * 3 * DIM);
                let w = core::slice::from_raw_parts_mut(
                    filter.ptr.cast::<f32>(),
                    DIM * FILTER * FILTER,
                );
                for slot in input.iter_mut() {
                    *slot = rng.next_f32();
                }
                for slot in w.iter_mut() {
                    *slot = rng.next_f32();
                }
            }
            let params = VisionConvParams {
                dim: DIM as u32,
                grid_w: GRID_W as u32,
                grid_h: GRID_H as u32,
            };
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(
                &raw mut c,
                gpu_find_kernel(env.gpu, c"lfm3_vision_conv".as_ptr()),
            );
            gpu_bind_buffer(&raw mut c, 0, &raw const bcx, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const filter, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const out, 0);
            gpu_copy_bytes(
                &raw mut c,
                3,
                (&raw const params).cast::<c_void>(),
                size_of::<VisionConvParams>(),
            );
            gpu_run_kernel(&raw mut c, 1, PATCHES as u32, 1, DIM as u32, 1, 1);
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let (px, py, patch) = walk_squares(GRID_W, GRID_H);
            let input = core::slice::from_raw_parts(bcx.ptr.cast::<f32>(), PATCHES * 3 * DIM);
            let w = core::slice::from_raw_parts(filter.ptr.cast::<f32>(), DIM * FILTER * FILTER);
            let o = core::slice::from_raw_parts(out.ptr.cast::<f32>(), PATCHES * DIM);
            let mut worst = 0.0_f64;
            for q in 0..PATCHES {
                for ch in 0..DIM {
                    let mut sum = 0.0_f64;
                    for dy in 0..FILTER {
                        for dx in 0..FILTER {
                            let nx = (px[q] + dx) as isize - ((FILTER / 2) as isize);
                            let ny = (py[q] + dy) as isize - ((FILTER / 2) as isize);
                            if nx < 0 || ny < 0 || nx >= GRID_W as isize || ny >= GRID_H as isize {
                                continue;
                            }
                            let near_base = patch[(ny as usize) * GRID_W + (nx as usize)] * 3 * DIM;
                            sum += f64::from(w[(ch * FILTER + dy) * FILTER + dx])
                                * f64::from(input[near_base + ch])
                                * f64::from(input[near_base + 2 * DIM + ch]);
                        }
                    }
                    let want = f64::from(input[q * 3 * DIM + DIM + ch]) * sum;
                    worst = worst.max((f64::from(o[q * DIM + ch]) - want).abs());
                }
            }
            assert!(
                worst < 1e-5,
                "the gated convolution sums the 3 x 3 patches around each patch of the grid, beyond it zero (worst={worst:.3e})"
            );
            free_all(&mut [bcx, filter, out]);
        }

        // Vision heads (per-head RMSNorm + 2D RoPE + BF16 values) check.
        {
            /// Grid width in patches.
            const GRID_W: usize = 8;
            /// Grid height in patches.
            const GRID_H: usize = 6;
            /// Total patch count.
            const ROWS: usize = GRID_W * GRID_H;
            /// Padded row capacity per head.
            const PADDED: usize = 128;

            let q = env.alloc_floats(ROWS * QUERY_HEADS * HEAD_DIM);
            let k = env.alloc_floats(ROWS * KEY_HEADS * HEAD_DIM);
            let v = env.alloc_floats(ROWS * KEY_HEADS * HEAD_DIM);
            let norms = env.alloc_floats(2 * HEAD_DIM);
            let inv_freq = env.alloc_floats(ROW_PAIRS);
            let qh = env.alloc_bytes(QUERY_HEADS * PADDED * HEAD_DIM * 2);
            let kh = env.alloc_bytes(KEY_HEADS * PADDED * HEAD_DIM * 2);
            let vh = env.alloc_bytes(KEY_HEADS * PADDED * HEAD_DIM * 2);

            {
                let qs = core::slice::from_raw_parts_mut(
                    q.ptr.cast::<f32>(),
                    ROWS * QUERY_HEADS * HEAD_DIM,
                );
                let ks = core::slice::from_raw_parts_mut(
                    k.ptr.cast::<f32>(),
                    ROWS * KEY_HEADS * HEAD_DIM,
                );
                let vs = core::slice::from_raw_parts_mut(
                    v.ptr.cast::<f32>(),
                    ROWS * KEY_HEADS * HEAD_DIM,
                );
                let w = core::slice::from_raw_parts_mut(norms.ptr.cast::<f32>(), 2 * HEAD_DIM);
                let freq = core::slice::from_raw_parts_mut(inv_freq.ptr.cast::<f32>(), ROW_PAIRS);
                for slot in qs.iter_mut() {
                    *slot = 3.0 * rng.next_f32();
                }
                for (k_slot, v_slot) in ks.iter_mut().zip(vs.iter_mut()) {
                    *k_slot = 3.0 * rng.next_f32();
                    *v_slot = rng.next_f32();
                }
                for slot in w.iter_mut() {
                    *slot = 1.0 + rng.next_f32() / 2.0;
                }
                for (i, slot) in freq.iter_mut().enumerate() {
                    *slot = 1.0_f32 / (1e6_f32).powf(((2 * i) as f32) / (PAIRS as f32));
                }
            }
            let params = VisionHeadsParams {
                rows: ROWS as u32,
                padded: PADDED as u32,
                grid_w: GRID_W as u32,
                eps: 1e-5_f32,
            };
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(
                &raw mut c,
                gpu_find_kernel(env.gpu, c"lfm3_vision_heads".as_ptr()),
            );
            gpu_bind_buffer(&raw mut c, 0, &raw const q, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const k, 0);
            gpu_bind_buffer(&raw mut c, 2, &raw const v, 0);
            gpu_bind_buffer(&raw mut c, 3, &raw const norms, 0);
            gpu_bind_buffer(&raw mut c, 4, &raw const norms, HEAD_DIM * 4);
            gpu_bind_buffer(&raw mut c, 5, &raw const inv_freq, 0);
            gpu_bind_buffer(&raw mut c, 6, &raw const qh, 0);
            gpu_bind_buffer(&raw mut c, 7, &raw const kh, 0);
            gpu_bind_buffer(&raw mut c, 8, &raw const vh, 0);
            gpu_copy_bytes(
                &raw mut c,
                9,
                (&raw const params).cast::<c_void>(),
                size_of::<VisionHeadsParams>(),
            );
            gpu_run_kernel(
                &raw mut c,
                (QUERY_HEADS + 2 * KEY_HEADS) as u32,
                ROWS as u32,
                1,
                PAIRS as u32,
                1,
                1,
            );
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let (px, py, _patch) = walk_squares(GRID_W, GRID_H);
            let qs =
                core::slice::from_raw_parts(q.ptr.cast::<f32>(), ROWS * QUERY_HEADS * HEAD_DIM);
            let ks = core::slice::from_raw_parts(k.ptr.cast::<f32>(), ROWS * KEY_HEADS * HEAD_DIM);
            let vs = core::slice::from_raw_parts(v.ptr.cast::<f32>(), ROWS * KEY_HEADS * HEAD_DIM);
            let w = core::slice::from_raw_parts(norms.ptr.cast::<f32>(), 2 * HEAD_DIM);
            let freq = core::slice::from_raw_parts(inv_freq.ptr.cast::<f32>(), ROW_PAIRS);
            let qh_u16 =
                core::slice::from_raw_parts(qh.ptr.cast::<u16>(), QUERY_HEADS * PADDED * HEAD_DIM);
            let kh_u16 =
                core::slice::from_raw_parts(kh.ptr.cast::<u16>(), KEY_HEADS * PADDED * HEAD_DIM);
            let vh_u16 =
                core::slice::from_raw_parts(vh.ptr.cast::<u16>(), KEY_HEADS * PADDED * HEAD_DIM);
            let mut worst = 0.0_f64;
            for r in 0..ROWS {
                for h in 0..(QUERY_HEADS + KEY_HEADS) {
                    let is_query = h < QUERY_HEADS;
                    let head = if is_query { h } else { h - QUERY_HEADS };
                    let src = if is_query {
                        let base = (r * QUERY_HEADS + head) * HEAD_DIM;
                        &qs[base..base + HEAD_DIM]
                    } else {
                        let base = (r * KEY_HEADS + head) * HEAD_DIM;
                        &ks[base..base + HEAD_DIM]
                    };
                    let weight = if is_query {
                        &w[..HEAD_DIM]
                    } else {
                        &w[HEAD_DIM..]
                    };
                    let dst_base = (head * PADDED + r) * HEAD_DIM;
                    let got = if is_query {
                        &qh_u16[dst_base..dst_base + HEAD_DIM]
                    } else {
                        &kh_u16[dst_base..dst_base + HEAD_DIM]
                    };
                    let squares: f64 = src
                        .iter()
                        .map(|&val| {
                            let d = f64::from(val);
                            d * d
                        })
                        .sum();
                    let scale = (1.0 / (squares / (HEAD_DIM as f64) + 1e-5_f64).sqrt()) as f32;
                    for i in 0..PAIRS {
                        let a = weight[i] * (src[i] * scale);
                        let b = weight[i + PAIRS] * (src[i + PAIRS] * scale);
                        let angle = if i < ROW_PAIRS {
                            (py[r] as f32) * freq[i]
                        } else {
                            (px[r] as f32) * freq[i - ROW_PAIRS]
                        };
                        let want_pair = [
                            a * angle.cos() - b * angle.sin(),
                            b * angle.cos() + a * angle.sin(),
                        ];
                        let have_pair = [bf16_value(got[i]), bf16_value(got[i + PAIRS])];
                        for j in 0..2 {
                            let rel = (f64::from(have_pair[j]) - f64::from(want_pair[j])).abs()
                                / f64::from(want_pair[j]).abs();
                            worst = worst.max(rel);
                        }
                    }
                }
            }
            let mut values_copied = true;
            for r in 0..ROWS {
                for h in 0..KEY_HEADS {
                    for i in 0..HEAD_DIM {
                        let got = vh_u16[(h * PADDED + r) * HEAD_DIM + i];
                        let want = bf16_bits(vs[(r * KEY_HEADS + h) * HEAD_DIM + i]);
                        values_copied &= got == want;
                    }
                }
            }
            assert!(
                worst <= ONE_BF16_STEP && values_copied,
                "the heads are normed and turned by each patch's row and column; values are copied as BF16 (worst={worst:.3e}, values_copied={values_copied})"
            );
            free_all(&mut [q, k, v, norms, inv_freq, qh, kh, vh]);
        }

        check_attention(
            &env,
            &mut rng,
            150,
            "every patch attends to every patch, 150 patches in tiles of 64",
        );
        check_attention(&env, &mut rng, 40, "40 patches, fewer than a tile");

        // Residual addition check.
        {
            /// Number of `f32` values added in place.
            const COUNT: usize = 1000;
            let x = env.alloc_floats(COUNT);
            let y = env.alloc_floats(COUNT);
            let mut want = vec![0.0_f32; COUNT];
            {
                let xs = core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), COUNT);
                let ys = core::slice::from_raw_parts_mut(y.ptr.cast::<f32>(), COUNT);
                for i in 0..COUNT {
                    xs[i] = rng.next_f32();
                    ys[i] = rng.next_f32();
                    want[i] = xs[i] + ys[i];
                }
            }
            let mut c = gpu_begin(env.gpu);
            gpu_select_kernel(
                &raw mut c,
                gpu_find_kernel(env.gpu, c"lfm3_vision_add".as_ptr()),
            );
            gpu_bind_buffer(&raw mut c, 0, &raw const x, 0);
            gpu_bind_buffer(&raw mut c, 1, &raw const y, 0);
            gpu_run_kernel(&raw mut c, (COUNT / 8) as u32, 1, 1, 8, 1, 1);
            gpu_commit(&raw mut c);
            gpu_sync(env.gpu);

            let got_bytes = core::slice::from_raw_parts(x.ptr, COUNT * size_of::<f32>());
            let want_bytes =
                core::slice::from_raw_parts(want.as_ptr().cast::<u8>(), COUNT * size_of::<f32>());
            assert_eq!(got_bytes, want_bytes, "a residual adds its values");
            free_all(&mut [x, y]);
        }

        env.close();
    }
}
