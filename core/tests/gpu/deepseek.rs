//! DeepSeek V4.1 Flash Metal integration tests.

use core::f32::consts::TAU;
use core::ffi::{c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;

use eremite_core::gpu::{
    Buf, Gpu, gpu_alloc, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_commit_residency,
    gpu_copy_bytes, gpu_find_kernel, gpu_free, gpu_new, gpu_run_kernel, gpu_run_kernel_indirect,
    gpu_select_kernel, gpu_set_resident, gpu_sync, gpu_times,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{MemorySlot, memory_free, memory_new, memory_shared};

/// Positive E2M1 FP4 magnitude table indexed by low 3 code bits.
const E2M1_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

unsafe extern "C" {
    /// Scales `x` by `2^exp` matching C `<math.h>` `ldexpf`.
    fn ldexpf(x: f32, exp: c_int) -> f32;
}

/// Deterministic 32-bit LCG matching the DeepSeek C GPU tests.
struct Lcg {
    /// Current 32-bit LCG state.
    state: u32,
}

impl Lcg {
    /// Creates an LCG initialized to `seed`.
    const fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next 32-bit unsigned integer.
    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.state
    }

    /// Returns a pseudo-random `f32` uniformly in `[-1, 1)`.
    fn uniform(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) / ((1u32 << 23) as f32) - 1.0
    }

    /// Fills `dst` with pseudo-random bytes from the top byte of each draw.
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for byte in dst {
            *byte = (self.next_u32() >> 24) as u8;
        }
    }

    /// Fills `dst` with pseudo-random floats scaled by `scale`.
    fn fill_floats(&mut self, dst: &mut [f32], scale: f32) {
        for slot in dst {
            *slot = self.uniform() * scale;
        }
    }
}

/// Returns the embedded Metal shader library source string via `kernel_library_source`.
fn embedded_library_str() -> &'static str {
    let mut len: usize = 0;
    // SAFETY: `kernel_library_source` returns a static UTF-8 buffer and writes its length.
    unsafe {
        let ptr_src = kernel_library_source(&raw mut len).cast::<u8>();
        let bytes = core::slice::from_raw_parts(ptr_src, len);
        core::str::from_utf8(bytes).expect("embedded Metal library is valid UTF-8")
    }
}

/// Compiles the embedded Metal library, optionally appending `extra` shader text.
unsafe fn compile_library(extra: Option<&str>) -> *mut Gpu {
    let base = embedded_library_str();
    match extra {
        Some(suffix) => {
            let mut combined = String::with_capacity(base.len() + 1 + suffix.len());
            combined.push_str(base);
            combined.push('\n');
            combined.push_str(suffix);
            // SAFETY: `combined` lives across synchronous `gpu_new` compilation.
            unsafe { gpu_new(combined.as_ptr().cast::<c_char>(), combined.len()) }
        }
        None => {
            // SAFETY: `base` is static UTF-8 source text.
            unsafe { gpu_new(base.as_ptr().cast::<c_char>(), base.len()) }
        }
    }
}

/// Every pipeline needed at model startup must exist in the embedded library.
#[test]
#[ignore = "requires Metal"]
fn gpu_deepseek_startup_pipelines() {
    // SAFETY: The compiled library and kernel names are live throughout the test.
    unsafe {
        let gpu = compile_library(None);
        let names = eremite_core::model::deepseek::startup_kernel_names();
        for (index, name) in names.enumerate() {
            assert_eq!(
                gpu_find_kernel(gpu, name.as_ptr()),
                index as c_int,
                "{name:?}"
            );
        }
    }
}

/// Frees every Metal buffer in `buffers`.
unsafe fn free_all(buffers: &mut [Buf]) {
    for buf in buffers {
        // SAFETY: Caller passes distinct live `Buf` values that are not reused afterward.
        unsafe { gpu_free(buf) };
    }
}

/// Returns whether the first `bytes` bytes of two mapped Metal buffers are bit-identical.
unsafe fn bufs_equal(a: &Buf, b: &Buf, bytes: usize) -> bool {
    // SAFETY: Caller ensures both `a` and `b` are mapped for at least `bytes` bytes.
    unsafe {
        core::slice::from_raw_parts(a.ptr, bytes) == core::slice::from_raw_parts(b.ptr, bytes)
    }
}

/// Returns `2^exp` as an exact normal `f32` (`-126 <= exp <= 127`).
const fn pow2_f32(exp: i32) -> f32 {
    f32::from_bits(((127 + exp) as u32) << 23)
}

/// Scales `x` by `2^exp` via libm `ldexpf`.
fn scale_pow2(x: f32, exp: c_int) -> f32 {
    // SAFETY: `ldexpf` is a pure scalar math function.
    unsafe { ldexpf(x, exp) }
}

/// Rounds `x` to IEEE-754 BF16 with ties to even and quiet-NaN preservation (`ref_bf16`).
const fn ref_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) as u16) | 0x40;
    }
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

/// Expands a raw BF16 bit pattern to `f32`.
const fn ref_from_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Truncates an `f32` to its upper 16 BF16 bits (for exact values or test bit patterns).
const fn bf16_trunc(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

/// Decodes an E2M1 FP4 nibble (`0..=15`) to `f32`.
const fn decode_e2m1(code: u8) -> f32 {
    let mag = E2M1_VALUES[(code & 7) as usize];
    if (code & 8) != 0 { -mag } else { mag }
}

/// Decodes a non-negative E4M3 FP8 scale byte to `f32`.
fn decode_e4m3(code: u8) -> f32 {
    let e = i32::from((code >> 3) & 15);
    let m = code & 7;
    if e != 0 {
        scale_pow2(1.0 + f32::from(m) / 8.0, e - 7)
    } else {
        scale_pow2(f32::from(m), -9)
    }
}

/// One routed expert entry matching `Expert` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ExpertEntry {
    /// Device addresses of the expert weight parts.
    p: [u64; 2],
    /// Alignment padding in the Metal descriptor.
    reserved: u64,
    /// Routing weight for this expert.
    weight: f32,
    /// Alignment padding.
    pad: f32,
}

/// Routed expert prefill tile descriptor matching `MoeTile` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MoeTile {
    /// Device addresses of the expert weight parts.
    p: [u64; 2],
    /// Alignment padding in the Metal descriptor.
    reserved: u64,
    /// First pair index in the tile.
    start: u32,
    /// Number of pairs in the tile.
    count: u32,
}

/// Compressor and index-key group descriptor matching `Groups` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct GroupsParams {
    /// Compression ratio (`1` or `2`).
    ratio: u32,
    /// Starting sequence position.
    start: u32,
    /// Starting input row index.
    row0: u32,
    /// Non-zero for packed output, zero for BF16 output.
    packed: u32,
    /// Byte offset inside each paged KV block.
    slice_off: u64,
    /// Log2 rows per page, or zero when flat.
    page_shift: u32,
    /// Alignment padding.
    pad: u32,
}

/// Index-scoring descriptor matching `Index` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct IndexParams {
    /// Starting query position.
    pos: u32,
    /// Index key compression ratio.
    ratio: u32,
    /// Output score row stride in elements.
    stride: u32,
    /// Candidate bitset word count per row, or zero to score every position.
    cand: u32,
    /// Non-zero when keys are packed MXFP4.
    packed: u32,
    /// Log2 rows per page, or zero when flat.
    page_shift: u32,
    /// Byte offset inside each paged KV block.
    slice_off: u64,
}

/// Window coordinate descriptor matching `Win` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct WinParams {
    /// Current sequence position.
    pos: u32,
    /// Ring base position.
    base: u32,
    /// Ring modulus.
    modulus: u32,
}

/// Attention descriptor matching `Att` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct AttParams {
    /// Sliding window ring coordinates.
    win: WinParams,
    /// First visible window position.
    first: u32,
    /// Non-zero when compressed rows are attended.
    comp_rows: u32,
    /// Non-zero when compressed rows use packed E2M1 + E4M3 format.
    packed: u32,
    /// Byte offset inside each paged KV block.
    slice_off: u64,
    /// Log2 rows per KV page, or zero when flat.
    page_shift: u32,
    /// Alignment padding.
    pad: u32,
}

/// Matrix-vector product parameters matching `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MvParams {
    /// Output row count.
    n: u32,
    /// Input column count.
    k: u32,
    /// Output rows sharing an input slice.
    group_rows: u32,
    /// Input offset between groups.
    group_k: u32,
    /// Whether outputs round to BF16.
    round: u32,
    /// Simdgroups splitting each output row quad.
    split: u32,
}

/// Multi-row matrix-vector product parameters matching `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MvmParams {
    /// Base matrix-vector product parameters.
    mv: MvParams,
    /// Batch row count.
    m: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Output row stride in floats.
    ldy: u32,
}

/// One tile of up to four token-slot pairs sharing a routed expert.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ExpertGroup {
    /// Device addresses of the expert weight parts.
    p: [u64; 2],
    /// Alignment padding in the Metal descriptor.
    reserved: u64,
    /// Active pair count in this group.
    count: u32,
    /// Alignment padding.
    pad: u32,
    /// Token row indices in this group.
    row: [u16; 4],
    /// Ascending expert slot indices in this group.
    slot: [u16; 4],
    /// Routing weights in this group.
    weight: [f32; 4],
}

/// Cached GPU addresses for one resident expert.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct LayerExpertAddr {
    /// Device addresses of the expert weight parts.
    p: [u64; 2],
    /// Alignment padding in the Metal descriptor.
    reserved: u64,
    /// Alignment padding.
    pad: u64,
}

/// Parameters for GPU-side resident expert group packing.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ResolveParams {
    /// Active batch row count.
    m: u32,
    /// Experts routed per row.
    topk: u32,
    /// Total experts in the layer table.
    num_experts: u32,
    /// Grid X width for the up kernel.
    up_x: u32,
    /// Grid X width for the down kernel.
    down_x: u32,
    /// Whether to copy routing records out.
    copy_rt: u32,
    /// Groups packed per threadgroup along grid Y.
    grp_div: u32,
}

/// Window key target descriptor for batched ring writes.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct KvWinTarget {
    /// Device address of the destination ring buffer.
    ring: u64,
    /// Window coordinate parameters.
    win: WinParams,
    /// Alignment padding.
    pad: u32,
}

/// Per-row buffer addresses and attention parameters for batched decode attention.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct AttTarget {
    /// Query buffer address.
    q: u64,
    /// Window ring buffer address.
    ring: u64,
    /// Compressed KV buffer address.
    comp: u64,
    /// Selected compressed index buffer address.
    sel: u64,
    /// RoPE cosine/sine table address.
    cs: u64,
    /// Output buffer address.
    o: u64,
    /// Attention parameters for this row.
    at: AttParams,
}

/// Matrix-matrix product parameters matching `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MmParams {
    /// Input row count.
    m: u32,
    /// Output column count.
    n: u32,
    /// Inner dimension.
    k: u32,
    /// Whether outputs round to BF16.
    round: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Output row stride in floats.
    ldy: u32,
}

const _: () = {
    assert!(size_of::<ExpertEntry>() == 32);
    assert!(size_of::<MoeTile>() == 32);
    assert!(size_of::<GroupsParams>() == 32);
    assert!(size_of::<IndexParams>() == 32);
    assert!(size_of::<AttParams>() == 40);
    assert!(size_of::<MvParams>() == 24);
    assert!(size_of::<MvmParams>() == 36);
    assert!(size_of::<ExpertGroup>() == 64);
    assert!(size_of::<LayerExpertAddr>() == 32);
    assert!(size_of::<ResolveParams>() == 28);
    assert!(size_of::<KvWinTarget>() == 24);
    assert!(size_of::<AttTarget>() == 88);
    assert!(size_of::<MmParams>() == 24);
};

/// Tests MXFP4 prompt activation staging (`gather_mxfp4`, `moe_up_m`, `act_quant`, `act_quant_mxfp4`, `moe_down_m`) against scalar `moe_up`.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_mxfp4_activation() {
    /// Batch row count.
    const M: usize = 32;
    /// Model hidden dimension.
    const K: usize = 5120;
    /// Expert intermediate dimension.
    const H: usize = 2304;
    /// Total E2M1 code bytes for three `H x K` matrices (two codes per byte).
    const EXPERT_W: usize = 3 * H * K / 2;
    /// Total E8M0 scale bytes for three `H x K` matrices (one scale per 32 codes).
    const EXPERT_S: usize = 3 * H * K / 32;

    // SAFETY: All GPU buffers are freed and residency updates committed before `memory_free`.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_library(None);

        let weights = gpu_alloc(gpu, slot, EXPERT_W + EXPERT_S);
        let entry = gpu_alloc(gpu, slot, size_of::<ExpertEntry>());
        let tiles = gpu_alloc(gpu, slot, size_of::<MoeTile>());
        let x = gpu_alloc(gpu, slot, M * K * 4);
        let ids = gpu_alloc(gpu, slot, M * 4);
        let pw = gpu_alloc(gpu, slot, M * 4);
        let xh = gpu_alloc(gpu, slot, (M + 64) * K * 2);
        let h = gpu_alloc(gpu, slot, M * H * 4);
        let quantized = gpu_alloc(gpu, slot, M * H * 4);
        let reference = gpu_alloc(gpu, slot, M * H * 4);
        let hh = gpu_alloc(gpu, slot, (M + 64) * H * 2);
        let y = gpu_alloc(gpu, slot, M * K * 4);

        gpu_set_resident(&raw const weights, 1);
        gpu_commit_residency(gpu);
        ptr::write_bytes(weights.ptr, 0x22, EXPERT_W);
        ptr::write_bytes(weights.ptr.add(EXPERT_W), 127, EXPERT_S);
        *entry.ptr.cast::<ExpertEntry>() = ExpertEntry {
            p: [weights.address, weights.address + EXPERT_W as u64],
            reserved: 0,
            weight: 1.0,
            pad: 0.0,
        };
        *tiles.ptr.cast::<MoeTile>() = MoeTile {
            p: [weights.address, weights.address + EXPERT_W as u64],
            reserved: 0,
            start: 0,
            count: M as u32,
        };
        ptr::write_bytes(xh.ptr, 0, xh.size);
        ptr::write_bytes(hh.ptr, 0, hh.size);

        {
            let ids_s = core::slice::from_raw_parts_mut(ids.ptr.cast::<i32>(), M);
            let pw_s = core::slice::from_raw_parts_mut(pw.ptr.cast::<f32>(), M);
            let x_s = core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), M * K);
            for r in 0..M {
                ids_s[r] = r as i32;
                pw_s[r] = 1.0;
                let value = if r == M - 1 {
                    pow2_f32(-31)
                } else if r.is_multiple_of(3) {
                    pow2_f32(-26)
                } else if r % 3 == 1 {
                    pow2_f32(-12)
                } else {
                    -pow2_f32(-12)
                };
                x_s[r * K..(r + 1) * K].fill(value);
            }
        }

        let scalar = gpu_find_kernel(gpu, c"moe_up".as_ptr());
        let gather = gpu_find_kernel(gpu, c"gather_mxfp4".as_ptr());
        let batch = gpu_find_kernel(gpu, c"moe_up_m".as_ptr());
        let quant = gpu_find_kernel(gpu, c"act_quant".as_ptr());
        let quant_scaled = gpu_find_kernel(gpu, c"act_quant_mxfp4".as_ptr());
        let down = gpu_find_kernel(gpu, c"moe_down_m".as_ptr());

        let count = M as u32;
        let mut cmd = gpu_begin(gpu);
        for r in 0..M {
            gpu_select_kernel(&raw mut cmd, scalar);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const entry, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const x, r * K * 4);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const reference, r * H * 4);
            gpu_run_kernel(&raw mut cmd, (H / 32) as u32, 1, 1, 256, 1, 1);
        }
        gpu_select_kernel(&raw mut cmd, gather);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const x, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const ids, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const xh, 0);
        gpu_run_kernel(&raw mut cmd, (K / 4 / 256) as u32, M as u32, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, batch);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const tiles, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const xh, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pw, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const h, 0);
        gpu_copy_bytes(&raw mut cmd, 4, (&raw const count).cast::<c_void>(), 4);
        gpu_run_kernel(&raw mut cmd, 1, (H / 64) as u32, 1, 128, 1, 1);

        gpu_select_kernel(&raw mut cmd, quant);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const quantized, 0);
        gpu_run_kernel(&raw mut cmd, (M * H / 256) as u32, 1, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, quant_scaled);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const hh, 0);
        gpu_run_kernel(&raw mut cmd, (M * H / 256) as u32, 1, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, down);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const tiles, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const hh, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const y, 0);
        gpu_copy_bytes(&raw mut cmd, 3, (&raw const count).cast::<c_void>(), 4);
        gpu_run_kernel(&raw mut cmd, 1, (K / 128) as u32, 1, 128, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);

        let ref_s = core::slice::from_raw_parts(reference.ptr.cast::<f32>(), M * H);
        let q_s = core::slice::from_raw_parts(quantized.ptr.cast::<f32>(), M * H);
        let y_s = core::slice::from_raw_parts(y.ptr.cast::<f32>(), M * K);
        let mut small = 0usize;
        let mut ordinary = 0usize;
        for r in 0..M {
            for d in 0..H {
                let a = ref_s[r * H + d];
                let b = q_s[r * H + d];
                if !a.is_finite() || !b.is_finite() || a.to_bits() != b.to_bits() {
                    if r.is_multiple_of(3) {
                        small += 1;
                    } else {
                        ordinary += 1;
                    }
                }
            }
        }
        let mut down_errors = 0usize;
        for r in 0..M {
            let expected = ref_from_bf16(ref_bf16(ref_s[r * H] * (H as f32)));
            let exp_bits = expected.to_bits();
            for &actual in &y_s[r * K..(r + 1) * K] {
                if !actual.is_finite() || actual.to_bits() != exp_bits {
                    down_errors += 1;
                }
            }
        }
        let gather_edge = *xh.ptr.cast::<u16>().add((M - 1) * K) != 1;
        let small_ref = ref_s[0];
        let small_staged = q_s[0];

        let exponents: [i32; 8] = [-31, -30, -26, -17, -12, -8, 0, 8];
        {
            let h_s = core::slice::from_raw_parts_mut(h.ptr.cast::<f32>(), M * H);
            for r in 0..M {
                let sign = if (r & 8) != 0 { -1.0_f32 } else { 1.0_f32 };
                let value = scale_pow2(sign, exponents[r % 8]);
                h_s[r * H..(r + 1) * H].fill(value);
            }
        }
        cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, quant_scaled);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const hh, 0);
        gpu_run_kernel(&raw mut cmd, (M * H / 256) as u32, 1, 1, 256, 1, 1);
        gpu_select_kernel(&raw mut cmd, down);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const tiles, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const hh, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const y, 0);
        gpu_copy_bytes(&raw mut cmd, 3, (&raw const count).cast::<c_void>(), 4);
        gpu_run_kernel(&raw mut cmd, 1, (K / 128) as u32, 1, 128, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);

        let h_ref = core::slice::from_raw_parts(h.ptr.cast::<f32>(), M * H);
        let y_edge = core::slice::from_raw_parts(y.ptr.cast::<f32>(), M * K);
        let mut edge_down = 0usize;
        for r in 0..M {
            let expected = ref_from_bf16(ref_bf16(h_ref[r * H] * (H as f32)));
            let exp_bits = expected.to_bits();
            for &actual in &y_edge[r * K..(r + 1) * K] {
                if !actual.is_finite() || actual.to_bits() != exp_bits {
                    edge_down += 1;
                }
            }
        }
        println!("small reference {small_ref:.9e}, prompt staging {small_staged:.9e}");
        assert_eq!(
            small, 0,
            "tiny activations quantize as the scalar kernel's do"
        );
        assert_eq!(
            ordinary, 0,
            "ordinary activations quantize as the scalar kernel's do"
        );
        assert_eq!(
            down_errors, 0,
            "the down products of the staged activations are exact"
        );
        assert!(!gather_edge, "the gather keeps half's smallest subnormal");
        assert_eq!(
            edge_down, 0,
            "activations from 2^-31 to 2^8 give exact down products"
        );

        free_all(&mut [
            weights, entry, tiles, x, ids, pw, xh, h, quantized, reference, hh, y,
        ]);
        gpu_commit_residency(gpu);
        memory_free(memory);
    }
}

/// Tests `compress` and `index_key` (flat and paged, packed and BF16) bit-for-bit against Metal reference kernels.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_packed_rows() {
    /// Reference Metal kernels rounding compressed rows and index keys into BF16.
    const REFERENCE: &str = r#"
kernel void compress_reference(device const float *kv [[buffer(0)]],
                               device const float *score [[buffer(1)]],
                               device const float *w [[buffer(2)]],
                               device const float2 *cs [[buffer(3)]],
                               device float *latent [[buffer(4)]],
                               device bfloat *rows [[buffer(5)]],
                               constant Groups &g [[buffer(6)]],
                               uint grp [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  uint2 p = uint2(g.ratio, g.start + grp * g.ratio);
  kv += (g.row0 + grp * g.ratio) * 512,
      score += (g.row0 + grp * g.ratio) * 512, latent += grp * 512;
  float v = kv[t];
  if (p.x == 2) {
    float a = score[t], b = score[512 + t], m = max(a, b);
    float ea = exp(a - m), eb = exp(b - m);
    v = bf((kv[t] * ea + kv[512 + t] * eb) / (ea + eb));
  }
  float r = rsqrt(tg_sum(v * v, tmp, t, 512) / 512 + 1e-20f);
  v = bf(w[t] * (v * r));
  latent[t] = v;
  v = rope1(v, t, 512, cs + p.y * 32, false);
  float amax = fabs(v);
  for (uint o = 1; o < 16; o <<= 1)
    amax = max(amax, simd_shuffle_xor(amax, o));
  float s = e4m3(max(amax, 6.0f * 0x1p-9f) / 6.0f);
  rows[(p.y / p.x) * 512 + t] = bfloat(e2m1(clamp(v / s, -6.0f, 6.0f)) * s);
}

kernel void index_key_reference(device const float *k [[buffer(0)]],
                                device const float *w [[buffer(1)]],
                                device const float2 *cs [[buffer(2)]],
                                device bfloat *keys [[buffer(3)]],
                                constant Groups &g [[buffer(4)]],
                                uint grp [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  uint ratio = g.ratio, pos = g.start + grp * ratio;
  float v = k[grp * 128 + t];
  float r = rsqrt(tg_sum(v * v, tmp, t, 128) / 128 + 1e-20f);
  v = rope1(bf(w[t] * (v * r)), t, 128, cs + pos * 32, false);
  keys[(pos / ratio) * 128 + t] = bfloat(fp4_act(v));
}
"#;
    /// Groups tested per pass.
    const GROUPS: usize = 64;
    /// Packed compressed row bytes (256 code bytes + 32 E4M3 scale bytes).
    const ROW_BYTES: usize = 288;
    /// Byte offset of E4M3 scales inside a packed compressed row.
    const ROW_SCALES: usize = 256;
    /// Packed index key bytes (64 code bytes + 4 E8M0 scale bytes).
    const KEY_BYTES: usize = 68;
    /// Byte offset of E8M0 scales inside a packed index key.
    const KEY_SCALES: usize = 64;
    /// Rows stored per KV page.
    const PAGE_ROWS: usize = 16;
    /// Log2 of `PAGE_ROWS`.
    const PAGE_SHIFT: u32 = 4;
    /// Number of KV pages covering `GROUPS`.
    const NPAGES: usize = GROUPS / PAGE_ROWS;

    // SAFETY: All GPU buffers are freed and residency updated before `memory_free`.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_library(Some(REFERENCE));
        let mut rng = Lcg::new(88_172_645);

        let compress = gpu_find_kernel(gpu, c"compress".as_ptr());
        let compress_ref = gpu_find_kernel(gpu, c"compress_reference".as_ptr());
        let index_key = gpu_find_kernel(gpu, c"index_key".as_ptr());
        let index_key_ref = gpu_find_kernel(gpu, c"index_key_reference".as_ptr());

        let rows = 2 * GROUPS + 2;
        let positions = 2 * GROUPS + 2;
        let kv = gpu_alloc(gpu, slot, rows * 512 * 4);
        let score = gpu_alloc(gpu, slot, rows * 512 * 4);
        let w = gpu_alloc(gpu, slot, 512 * 4);
        let cs = gpu_alloc(gpu, slot, positions * 32 * 8);
        let latent = gpu_alloc(gpu, slot, GROUPS * 512 * 4);
        let latent_ref = gpu_alloc(gpu, slot, GROUPS * 512 * 4);
        let packed = gpu_alloc(gpu, slot, GROUPS * ROW_BYTES);
        let bf16 = gpu_alloc(gpu, slot, GROUPS * 512 * 2);
        let k = gpu_alloc(gpu, slot, GROUPS * 128 * 4);
        let kw = gpu_alloc(gpu, slot, 128 * 4);
        let keys = gpu_alloc(gpu, slot, GROUPS * KEY_BYTES);
        let keys_bf16 = gpu_alloc(gpu, slot, GROUPS * 128 * 2);
        let kernel_rows = gpu_alloc(gpu, slot, GROUPS * 512 * 2);
        let kernel_keys = gpu_alloc(gpu, slot, GROUPS * 128 * 2);

        let page_comp_off = 512usize;
        let page_key_off = page_comp_off + PAGE_ROWS * 512 * 2;
        let page_bytes = page_key_off + PAGE_ROWS * 128 * 2;
        let mut pages = [Buf::default(); NPAGES];
        let page_addrs = gpu_alloc(gpu, slot, NPAGES * size_of::<u64>());
        for (p, page) in pages.iter_mut().enumerate() {
            *page = gpu_alloc(gpu, slot, page_bytes);
            gpu_set_resident(page, 1);
            *page_addrs.ptr.cast::<u64>().add(p) = page.address + u64::from(page.off);
        }
        gpu_commit_residency(gpu);

        {
            let cs_s = core::slice::from_raw_parts_mut(cs.ptr.cast::<f32>(), positions * 32 * 2);
            for pair in cs_s.as_chunks_mut::<2>().0 {
                let angle = TAU * ((rng.next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                pair[0] = angle.cos();
                pair[1] = angle.sin();
            }
            let kv_s = core::slice::from_raw_parts_mut(kv.ptr.cast::<f32>(), rows * 512);
            let sc_s = core::slice::from_raw_parts_mut(score.ptr.cast::<f32>(), rows * 512);
            for r in 0..rows {
                for i in 0..512 {
                    let scale = if r < 2 {
                        0.0
                    } else {
                        scale_pow2(1.0, (rng.next_u32() % 12) as i32 - 6)
                    };
                    kv_s[r * 512 + i] = scale * rng.uniform();
                    sc_s[r * 512 + i] = rng.uniform();
                }
            }
            let k_s = core::slice::from_raw_parts_mut(k.ptr.cast::<f32>(), GROUPS * 128);
            for g in 0..GROUPS {
                for slot_k in &mut k_s[g * 128..(g + 1) * 128] {
                    *slot_k = if g == 0 {
                        0.0
                    } else {
                        let u = rng.uniform();
                        let exp = (rng.next_u32() % 12) as i32 - 6;
                        scale_pow2(u, exp)
                    };
                }
            }
        }

        let weight_exponents: [i32; 3] = [0, -12, 3];
        for &w_exp in &weight_exponents {
            for ratio in 1u32..=2u32 {
                {
                    let w_s = core::slice::from_raw_parts_mut(w.ptr.cast::<f32>(), 512);
                    for slot_w in w_s {
                        *slot_w = scale_pow2(
                            0.5 + ((rng.next_u32() >> 8) as f32) / ((1u32 << 24) as f32),
                            w_exp,
                        );
                    }
                    let kw_s = core::slice::from_raw_parts_mut(kw.ptr.cast::<f32>(), 128);
                    for slot_kw in kw_s {
                        *slot_kw = scale_pow2(
                            0.5 + ((rng.next_u32() >> 8) as f32) / ((1u32 << 24) as f32),
                            w_exp,
                        );
                    }
                }
                ptr::write_bytes(packed.ptr, 0, packed.size);
                ptr::write_bytes(keys.ptr, 0, keys.size);
                ptr::write_bytes(kernel_rows.ptr, 0, kernel_rows.size);
                ptr::write_bytes(kernel_keys.ptr, 0, kernel_keys.size);

                let mut cmd = gpu_begin(gpu);
                for pass in 0..3 {
                    let g = GroupsParams {
                        ratio,
                        start: 0,
                        row0: 0,
                        packed: u32::from(pass == 0),
                        slice_off: 0,
                        page_shift: 0,
                        pad: 0,
                    };
                    let rows_out = match pass {
                        0 => &raw const packed,
                        1 => &raw const bf16,
                        _ => &raw const kernel_rows,
                    };
                    let keys_out = match pass {
                        0 => &raw const keys,
                        1 => &raw const keys_bf16,
                        _ => &raw const kernel_keys,
                    };
                    gpu_select_kernel(
                        &raw mut cmd,
                        if pass == 1 { compress_ref } else { compress },
                    );
                    gpu_bind_buffer(&raw mut cmd, 0, &raw const kv, 0);
                    gpu_bind_buffer(&raw mut cmd, 1, &raw const score, 0);
                    gpu_bind_buffer(&raw mut cmd, 2, &raw const w, 0);
                    gpu_bind_buffer(&raw mut cmd, 3, &raw const cs, 0);
                    gpu_bind_buffer(
                        &raw mut cmd,
                        4,
                        if pass == 1 {
                            &raw const latent_ref
                        } else {
                            &raw const latent
                        },
                        0,
                    );
                    gpu_bind_buffer(&raw mut cmd, 5, rows_out, 0);
                    gpu_copy_bytes(
                        &raw mut cmd,
                        6,
                        (&raw const g).cast::<c_void>(),
                        size_of::<GroupsParams>(),
                    );
                    gpu_run_kernel(&raw mut cmd, GROUPS as u32, 1, 1, 512, 1, 1);

                    gpu_select_kernel(
                        &raw mut cmd,
                        if pass == 1 { index_key_ref } else { index_key },
                    );
                    gpu_bind_buffer(&raw mut cmd, 0, &raw const k, 0);
                    gpu_bind_buffer(&raw mut cmd, 1, &raw const kw, 0);
                    gpu_bind_buffer(&raw mut cmd, 2, &raw const cs, 0);
                    gpu_bind_buffer(&raw mut cmd, 3, keys_out, 0);
                    gpu_copy_bytes(
                        &raw mut cmd,
                        4,
                        (&raw const g).cast::<c_void>(),
                        size_of::<GroupsParams>(),
                    );
                    gpu_run_kernel(&raw mut cmd, GROUPS as u32, 1, 1, 128, 1, 1);
                }
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);

                for form in 0u32..2u32 {
                    for page in &pages {
                        ptr::write_bytes(page.ptr, 0, page_bytes);
                    }
                    let gc = GroupsParams {
                        ratio,
                        start: 0,
                        row0: 0,
                        packed: form,
                        slice_off: page_comp_off as u64,
                        page_shift: PAGE_SHIFT,
                        pad: 0,
                    };
                    let gk = GroupsParams {
                        ratio,
                        start: 0,
                        row0: 0,
                        packed: form,
                        slice_off: page_key_off as u64,
                        page_shift: PAGE_SHIFT,
                        pad: 0,
                    };
                    cmd = gpu_begin(gpu);
                    gpu_select_kernel(&raw mut cmd, compress);
                    gpu_bind_buffer(&raw mut cmd, 0, &raw const kv, 0);
                    gpu_bind_buffer(&raw mut cmd, 1, &raw const score, 0);
                    gpu_bind_buffer(&raw mut cmd, 2, &raw const w, 0);
                    gpu_bind_buffer(&raw mut cmd, 3, &raw const cs, 0);
                    gpu_bind_buffer(&raw mut cmd, 4, &raw const latent, 0);
                    gpu_bind_buffer(&raw mut cmd, 5, &raw const page_addrs, 0);
                    gpu_copy_bytes(
                        &raw mut cmd,
                        6,
                        (&raw const gc).cast::<c_void>(),
                        size_of::<GroupsParams>(),
                    );
                    gpu_run_kernel(&raw mut cmd, GROUPS as u32, 1, 1, 512, 1, 1);

                    gpu_select_kernel(&raw mut cmd, index_key);
                    gpu_bind_buffer(&raw mut cmd, 0, &raw const k, 0);
                    gpu_bind_buffer(&raw mut cmd, 1, &raw const kw, 0);
                    gpu_bind_buffer(&raw mut cmd, 2, &raw const cs, 0);
                    gpu_bind_buffer(&raw mut cmd, 3, &raw const page_addrs, 0);
                    gpu_copy_bytes(
                        &raw mut cmd,
                        4,
                        (&raw const gk).cast::<c_void>(),
                        size_of::<GroupsParams>(),
                    );
                    gpu_run_kernel(&raw mut cmd, GROUPS as u32, 1, 1, 128, 1, 1);
                    gpu_commit(&raw mut cmd);
                    gpu_sync(gpu);

                    let rb = if form != 0 { ROW_BYTES } else { 512 * 2 };
                    let kb = if form != 0 { KEY_BYTES } else { 128 * 2 };
                    let flat_r = if form != 0 {
                        packed.ptr
                    } else {
                        kernel_rows.ptr
                    };
                    let flat_k = if form != 0 { keys.ptr } else { kernel_keys.ptr };
                    let mut paged_ok = true;
                    for (p, page) in pages.iter().enumerate() {
                        let pr = core::slice::from_raw_parts(
                            page.ptr.add(page_comp_off),
                            PAGE_ROWS * rb,
                        );
                        let fr = core::slice::from_raw_parts(
                            flat_r.add(p * PAGE_ROWS * rb),
                            PAGE_ROWS * rb,
                        );
                        let pk =
                            core::slice::from_raw_parts(page.ptr.add(page_key_off), PAGE_ROWS * kb);
                        let fk = core::slice::from_raw_parts(
                            flat_k.add(p * PAGE_ROWS * kb),
                            PAGE_ROWS * kb,
                        );
                        paged_ok &= pr == fr && pk == fk;
                    }
                    let form_label = if form != 0 { "packed" } else { "BF16" };
                    assert!(
                        paged_ok,
                        "ratio {ratio}, norm weights near 2^{w_exp}, {form_label}: paged compress and index_key match flat bit-for-bit across {NPAGES} pages"
                    );
                }

                let mut rows_same = true;
                let mut keys_same = true;
                let mut small_scales = 0usize;
                let mut zeros = true;
                let packed_s = core::slice::from_raw_parts(packed.ptr, GROUPS * ROW_BYTES);
                let bf16_s = core::slice::from_raw_parts(bf16.ptr.cast::<u16>(), GROUPS * 512);
                let keys_s = core::slice::from_raw_parts(keys.ptr, GROUPS * KEY_BYTES);
                let keys_bf16_s =
                    core::slice::from_raw_parts(keys_bf16.ptr.cast::<u16>(), GROUPS * 128);
                for r in 0..GROUPS {
                    let row = &packed_s[r * ROW_BYTES..(r + 1) * ROW_BYTES];
                    let want = &bf16_s[r * 512..(r + 1) * 512];
                    for (i, &want_bits) in want.iter().enumerate() {
                        let code = (row[i / 2] >> ((i % 2) * 4)) & 15;
                        let v = decode_e2m1(code) * decode_e4m3(row[ROW_SCALES + i / 16]);
                        rows_same &= bf16_trunc(v) == want_bits;
                        if r == 0 {
                            zeros &= v == 0.0;
                        }
                    }
                    for &scale_byte in &row[ROW_SCALES..ROW_SCALES + 512 / 16] {
                        if ((scale_byte >> 3) & 15) == 0 {
                            small_scales += 1;
                        }
                    }
                    let key = &keys_s[r * KEY_BYTES..(r + 1) * KEY_BYTES];
                    let want_key = &keys_bf16_s[r * 128..(r + 1) * 128];
                    for (i, &want_bits) in want_key.iter().enumerate() {
                        let code = (key[i / 2] >> ((i % 2) * 4)) & 15;
                        let v = scale_pow2(
                            decode_e2m1(code),
                            i32::from(key[KEY_SCALES + i / 32]) - 127,
                        );
                        keys_same &= bf16_trunc(v) == want_bits;
                    }
                }
                let latents_same = bufs_equal(&latent, &latent_ref, GROUPS * 512 * 4);
                assert!(
                    rows_same && latents_same && zeros,
                    "ratio {ratio}, norm weights near 2^{w_exp}: the packed rows hold the reference rows' values ({small_scales} of their scales subnormal)"
                );
                assert!(
                    keys_same,
                    "ratio {ratio}, norm weights near 2^{w_exp}: the packed index keys hold the reference keys' values"
                );
                assert!(
                    bufs_equal(&kernel_rows, &bf16, kernel_rows.size)
                        && bufs_equal(&kernel_keys, &keys_bf16, kernel_keys.size),
                    "ratio {ratio}, norm weights near 2^{w_exp}: the BF16 rows and index keys are the reference's, bit for bit"
                );
            }
        }

        // A shared key and a private key on each of several pages. Each result
        // uses its own selection order, including the shorter middle list.
        let picks: [&[u32]; 3] = [&[0, 15, 16, 48, 63], &[15, 32, 63], &[0, 17, 31, 48, 62]];
        let stride = 513;
        let row_words = DS_HEAD_DIM as usize;
        let ids_bytes = picks.len() * stride * size_of::<u32>();
        let expanded_bytes = picks.len() * (stride - 1) * row_words * size_of::<u16>();
        let lists = gpu_alloc(gpu, slot, ids_bytes);
        let local = gpu_alloc(gpu, slot, expanded_bytes + ids_bytes);
        for (j, ids) in picks.iter().enumerate() {
            let list = lists.ptr.cast::<u32>().add(j * stride);
            *list = ids.len() as u32;
            ptr::copy_nonoverlapping(ids.as_ptr(), list.add(1), ids.len());
        }
        let layout = [page_comp_off as u64, u64::from(PAGE_SHIFT)];
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(
            &raw mut cmd,
            gpu_find_kernel(gpu, c"gather_selected_kv".as_ptr()),
        );
        gpu_bind_buffer(&raw mut cmd, 0, &raw const page_addrs, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const lists, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const local, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const local, expanded_bytes);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            layout.as_ptr().cast(),
            size_of::<[u64; 2]>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            picks[0].len() as u32,
            picks.len() as u32,
            1,
            DS_HEAD_DIM / 4,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);
        let remap =
            core::slice::from_raw_parts(local.ptr.add(expanded_bytes).cast::<u32>(), ids_bytes / 4);
        let vectors = &local.as_slice::<u16>()[..expanded_bytes / 2];
        let reference = bf16.as_slice::<u16>();
        for (j, ids) in picks.iter().enumerate() {
            assert_eq!(remap[j * stride] as usize, ids.len());
            for (i, &id) in ids.iter().enumerate() {
                let placed = remap[j * stride + 1 + i] as usize;
                if let Ok(common) = picks[0].binary_search(&id) {
                    assert_eq!(placed, common);
                }
                let offset = id as usize * row_words;
                let start = placed * row_words;
                assert_eq!(
                    &vectors[start..start + row_words],
                    &reference[offset..offset + row_words]
                );
            }
        }
        free_all(&mut pages);
        free_all(&mut [
            local,
            lists,
            page_addrs,
            kv,
            score,
            w,
            cs,
            latent,
            latent_ref,
            packed,
            bf16,
            k,
            kw,
            keys,
            keys_bf16,
            kernel_rows,
            kernel_keys,
        ]);
        gpu_commit_residency(gpu);
        memory_free(memory);
    }
}

/// Shared GPU buffers used by `gpu_index_scores` dispatches.
struct IndexScoreBufs {
    /// Compiled GPU handle.
    gpu: *mut Gpu,
    /// Query matrix buffer (`ROWS * 4096` FP32).
    q: Buf,
    /// Per-head scoring weight buffer (`ROWS * 32` FP32).
    w: Buf,
    /// RoPE cosine/sine table buffer.
    cs: Buf,
    /// Candidate bitset buffer (`ROWS * WORDS` `u32`).
    cand: Buf,
}

impl IndexScoreBufs {
    /// Dispatches `kernel` over `rows` queries `repeat` times and returns average GPU microseconds.
    unsafe fn run(
        &self,
        kernel: c_int,
        keys: &Buf,
        ix: IndexParams,
        rows: u32,
        score: &Buf,
        repeat: u32,
    ) -> f64 {
        let seen = (ix.pos + rows) / ix.ratio;
        // SAFETY: All bound GPU buffers live for `&self` and remain untouched until `gpu_sync`.
        unsafe {
            let before = gpu_times(self.gpu).busy_seconds;
            let mut cmd = gpu_begin(self.gpu);
            gpu_select_kernel(&raw mut cmd, kernel);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const self.q, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const self.w, 0);
            gpu_bind_buffer(&raw mut cmd, 2, keys, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const self.cs, 0);
            gpu_bind_buffer(&raw mut cmd, 4, score, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const ix).cast::<c_void>(),
                size_of::<IndexParams>(),
            );
            gpu_bind_buffer(&raw mut cmd, 6, &raw const self.cand, 0);
            for _ in 0..repeat {
                gpu_run_kernel(&raw mut cmd, seen.div_ceil(256), rows, 1, 256, 1, 1);
            }
            gpu_commit(&raw mut cmd);
            gpu_sync(self.gpu);
            (gpu_times(self.gpu).busy_seconds - before) * 1e6 / f64::from(repeat)
        }
    }
}

/// Tests `index_score` with and without candidate blocks, BF16 and packed, flat and paged, against a reference kernel.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_index_scores() {
    /// Reference Metal kernel scoring every position without candidate block skipping.
    const REFERENCE: &str = r#"
kernel void index_score_reference(
    device const float *q [[buffer(0)]], device const float *wts [[buffer(1)]],
    device const bfloat *keys [[buffer(2)]],
    device const float2 *cs [[buffer(3)]], device float *score [[buffer(4)]],
    constant Index &ix [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  threadgroup float4 qs[32 * 32];
  uint row = g.y, gid = g.x * 256 + t;
  uint2 p = uint2((ix.pos + row + 1) / ix.ratio, ix.pos + row);
  q += row * 4096, wts += row * 32, score += row * ix.stride;
  threadgroup float ws[32];
  threadgroup float *qf = (threadgroup float *)qs;
  for (uint i = t; i < 4096; i += 256)
    qf[i] = fp4_act(rope1(q[i], i % 128, 128, cs + p.y * 32, false));
  if (t < 32) ws[t] = bf(wts[t] * 0.015625f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gid >= p.x) return;
  device const bfloat4 *kr = (device const bfloat4 *)(keys + gid * 128);
  float acc[32];
  for (uint h = 0; h < 32; h++) acc[h] = 0;
  for (uint d = 0; d < 32; d++) {
    float4 k = float4(kr[d]);
    for (uint h = 0; h < 32; h++) acc[h] += dot(qs[h * 32 + d], k);
  }
  float total = 0;
  for (uint h = 0; h < 32; h++) total += max(acc[h], 0.0f) * ws[h];
  score[gid] = total;
}
"#;
    /// Display labels for BF16 and packed key modes.
    const FORMS: [&str; 2] = ["BF16", "packed"];
    /// Query rows allocated for testing and timing.
    const ROWS: usize = 256;
    /// Total key positions across the buffer.
    const POSITIONS: usize = 65_536;
    /// 32-bit candidate bitset words per query row (1 bit per 8 positions plus guard word).
    const WORDS: usize = POSITIONS / 256 + 1;
    /// Distinct NaN payload pre-filled into score positions that must remain untouched.
    const UNTOUCHED: u32 = 0x7fc0_beef;
    /// Packed index key byte size (64 E2M1 code bytes + 4 E8M0 scale bytes).
    const KEY_BYTES: usize = 68;
    /// Byte offset of E8M0 scales inside one packed index key.
    const SCALES: usize = 64;
    /// Key rows stored per page in the paged parity check.
    const PAGE_ROWS: usize = 256;
    /// Log2 of `PAGE_ROWS`.
    const PAGE_SHIFT: u32 = 8;
    /// Total pages covering `POSITIONS`.
    const NPAGES: usize = POSITIONS / PAGE_ROWS;
    /// Byte offset of the BF16 slice inside each page.
    const BF16_OFF: usize = 512;
    /// Byte offset of the packed slice inside each page.
    const PACKED_OFF: usize = BF16_OFF + PAGE_ROWS * 128 * 2;
    /// Total byte size of one page buffer.
    const PAGE_BYTES: usize = PACKED_OFF + PAGE_ROWS * KEY_BYTES;

    /// Fills `score` with `UNTOUCHED`.
    unsafe fn clear_score(score: &Buf) {
        // SAFETY: `score` holds `ROWS * POSITIONS` `u32` elements.
        let slice =
            unsafe { core::slice::from_raw_parts_mut(score.ptr.cast::<u32>(), ROWS * POSITIONS) };
        slice.fill(UNTOUCHED);
    }

    /// Populates one row's candidate bitset according to pattern `kind` across `nb` blocks.
    fn fill_candidates(bits: &mut [u32], nb: usize, kind: usize, rng: &mut Lcg) {
        bits.fill(0);
        for b in 0..nb {
            let word = b / 32;
            let selected = match kind {
                0 => true,
                1 => (rng.next_u32() >> 31) != 0,
                2 => rng.next_u32().is_multiple_of(8),
                3 => false,
                4 => word.is_multiple_of(3),
                _ => (b % 32) < (word % 33),
            };
            if selected || b + 1 == nb {
                bits[word] |= 1u32 << (b % 32);
            }
        }
    }

    // SAFETY: All GPU buffers are freed and residency updated before `memory_free`.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_library(Some(REFERENCE));
        let mut rng = Lcg::new(12_345);

        let every = gpu_find_kernel(gpu, c"index_score_reference".as_ptr());
        let scored = gpu_find_kernel(gpu, c"index_score".as_ptr());
        let bufs = IndexScoreBufs {
            gpu,
            q: gpu_alloc(gpu, slot, ROWS * 4096 * 4),
            w: gpu_alloc(gpu, slot, ROWS * 32 * 4),
            cs: gpu_alloc(gpu, slot, (POSITIONS + ROWS) * 32 * 8),
            cand: gpu_alloc(gpu, slot, ROWS * WORDS * 4),
        };
        let keys = gpu_alloc(gpu, slot, POSITIONS * 128 * 2);
        let packed = gpu_alloc(gpu, slot, POSITIONS * KEY_BYTES);
        let score0 = gpu_alloc(gpu, slot, ROWS * POSITIONS * 4);
        let score1 = gpu_alloc(gpu, slot, ROWS * POSITIONS * 4);

        {
            let q_s = core::slice::from_raw_parts_mut(bufs.q.ptr.cast::<f32>(), ROWS * 4096);
            for slot_q in q_s {
                *slot_q = rng.uniform();
            }
            let w_s = core::slice::from_raw_parts_mut(bufs.w.ptr.cast::<f32>(), ROWS * 32);
            for slot_w in w_s {
                *slot_w = ((rng.next_u32() >> 8) as f32) / ((1u32 << 24) as f32) - 0.25;
            }
            let packed_s = core::slice::from_raw_parts_mut(packed.ptr, POSITIONS * KEY_BYTES);
            let keys_s = core::slice::from_raw_parts_mut(keys.ptr.cast::<u16>(), POSITIONS * 128);
            for p in 0..POSITIONS {
                let key = &mut packed_s[p * KEY_BYTES..(p + 1) * KEY_BYTES];
                for byte in &mut key[..SCALES] {
                    *byte = (rng.next_u32() >> 24) as u8;
                }
                for byte in &mut key[SCALES..SCALES + 4] {
                    *byte = (124 + rng.next_u32() % 6) as u8;
                }
                let dst = &mut keys_s[p * 128..(p + 1) * 128];
                for (i, slot_k) in dst.iter_mut().enumerate() {
                    let code = (key[i / 2] >> ((i % 2) * 4)) & 15;
                    let v = scale_pow2(decode_e2m1(code), i32::from(key[SCALES + i / 32]) - 127);
                    *slot_k = bf16_trunc(v);
                }
            }
            let cs_s = core::slice::from_raw_parts_mut(
                bufs.cs.ptr.cast::<f32>(),
                (POSITIONS + ROWS) * 32 * 2,
            );
            for p in 0..(POSITIONS + ROWS) {
                for i in 0..32 {
                    let angle = (p as f32) * (10_000.0_f32).powf(-(i as f32) / 32.0);
                    let base = (p * 32 + i) * 2;
                    cs_s[base] = angle.cos();
                    cs_s[base + 1] = angle.sin();
                }
            }
        }

        let starts: [(u32, u32); 5] = [(0, 1), (300, 1), (5_000, 2), (20_000, 1), (40_001, 2)];
        for form in 0u32..2u32 {
            let key_buf = if form != 0 { &packed } else { &keys };
            for &(pos, ratio) in &starts {
                let ix = IndexParams {
                    pos,
                    ratio,
                    stride: POSITIONS as u32,
                    cand: 0,
                    packed: form,
                    page_shift: 0,
                    slice_off: 0,
                };
                let rows = 48u32;
                clear_score(&score0);
                clear_score(&score1);
                let _ = bufs.run(every, &keys, ix, rows, &score0, 1);
                let _ = bufs.run(scored, key_buf, ix, rows, &score1, 1);
                let b = core::slice::from_raw_parts(score1.ptr.cast::<u32>(), ROWS * POSITIONS);
                let mut written = 0u64;
                for r in 0..rows {
                    let count = ((ix.pos + r + 1) / ix.ratio) as usize;
                    let row_slice = &b[(r as usize) * POSITIONS..(r as usize) * POSITIONS + count];
                    written += row_slice.iter().filter(|&&v| v != UNTOUCHED).count() as u64;
                }
                assert!(
                    bufs_equal(&score0, &score1, ROWS * POSITIONS * 4) && written > 0,
                    "{} keys without candidates, from position {} with ratio {}, every score is equal",
                    FORMS[form as usize],
                    ix.pos,
                    ix.ratio,
                );
            }
        }

        for form in 0u32..2u32 {
            let key_buf = if form != 0 { &packed } else { &keys };
            for kind in 0usize..6usize {
                let ix = IndexParams {
                    pos: 20_000 - 5 * (kind as u32),
                    ratio: 1,
                    stride: POSITIONS as u32,
                    cand: WORDS as u32,
                    packed: form,
                    page_shift: 0,
                    slice_off: 0,
                };
                let rows = 48usize;
                {
                    let cand_s =
                        core::slice::from_raw_parts_mut(bufs.cand.ptr.cast::<u32>(), ROWS * WORDS);
                    for r in 0..rows {
                        let nb = ((ix.pos as usize) + r + 1).div_ceil(8);
                        fill_candidates(
                            &mut cand_s[r * WORDS..(r + 1) * WORDS],
                            nb,
                            kind,
                            &mut rng,
                        );
                    }
                }
                clear_score(&score0);
                clear_score(&score1);
                let all = IndexParams { cand: 0, ..ix };
                let _ = bufs.run(every, &keys, all, rows as u32, &score0, 1);
                let _ = bufs.run(scored, key_buf, ix, rows as u32, &score1, 1);

                let a = core::slice::from_raw_parts(score0.ptr.cast::<u32>(), ROWS * POSITIONS);
                let b = core::slice::from_raw_parts(score1.ptr.cast::<u32>(), ROWS * POSITIONS);
                let cand_ref =
                    core::slice::from_raw_parts(bufs.cand.ptr.cast::<u32>(), ROWS * WORDS);
                let mut kept = 0u64;
                let mut skipped = 0u64;
                let mut same = true;
                for r in 0..rows {
                    if !same {
                        break;
                    }
                    let bits = &cand_ref[r * WORDS..(r + 1) * WORDS];
                    let n = (ix.pos as usize) + r + 1;
                    for i in 0..POSITIONS {
                        let in_cand = i < n && ((bits[i >> 8] >> ((i >> 3) & 31)) & 1) != 0;
                        let want = if in_cand {
                            a[r * POSITIONS + i]
                        } else {
                            UNTOUCHED
                        };
                        let got = b[r * POSITIONS + i];
                        if (in_cand && want == UNTOUCHED) || got != want {
                            let reason = if in_cand && want == UNTOUCHED {
                                "the reference left a candidate unscored"
                            } else if in_cand {
                                "a candidate's score differs"
                            } else {
                                "a score outside the candidates was written"
                            };
                            println!("row {r}, position {i}: {reason}");
                            same = false;
                            break;
                        }
                        if in_cand {
                            kept += 1;
                        } else if i < n {
                            skipped += 1;
                        }
                    }
                }
                assert!(
                    same,
                    "{} keys with candidates of kind {kind}, {kept} scores are equal and {skipped} positions left out",
                    FORMS[form as usize],
                );
            }
        }

        let mut pages = vec![Buf::default(); NPAGES];
        let page_addrs = gpu_alloc(gpu, slot, NPAGES * size_of::<u64>());
        for (p, page) in pages.iter_mut().enumerate() {
            *page = gpu_alloc(gpu, slot, PAGE_BYTES);
            gpu_set_resident(page, 1);
            ptr::copy_nonoverlapping(
                keys.ptr.add(p * PAGE_ROWS * 128 * 2),
                page.ptr.add(BF16_OFF),
                PAGE_ROWS * 128 * 2,
            );
            ptr::copy_nonoverlapping(
                packed.ptr.add(p * PAGE_ROWS * KEY_BYTES),
                page.ptr.add(PACKED_OFF),
                PAGE_ROWS * KEY_BYTES,
            );
            *page_addrs.ptr.cast::<u64>().add(p) = page.address + u64::from(page.off);
        }
        gpu_commit_residency(gpu);

        for form in 0u32..2u32 {
            let flat = IndexParams {
                pos: 20_000,
                ratio: 1,
                stride: POSITIONS as u32,
                cand: WORDS as u32,
                packed: form,
                page_shift: 0,
                slice_off: 0,
            };
            let paged = IndexParams {
                page_shift: PAGE_SHIFT,
                slice_off: if form != 0 {
                    PACKED_OFF as u64
                } else {
                    BF16_OFF as u64
                },
                ..flat
            };
            let rows = 48usize;
            {
                let cand_s =
                    core::slice::from_raw_parts_mut(bufs.cand.ptr.cast::<u32>(), ROWS * WORDS);
                for r in 0..rows {
                    let nb = ((flat.pos as usize) + r + 1).div_ceil(8);
                    fill_candidates(&mut cand_s[r * WORDS..(r + 1) * WORDS], nb, 1, &mut rng);
                }
            }
            clear_score(&score0);
            clear_score(&score1);
            let _ = bufs.run(
                scored,
                if form != 0 { &packed } else { &keys },
                flat,
                rows as u32,
                &score0,
                1,
            );
            let _ = bufs.run(scored, &page_addrs, paged, rows as u32, &score1, 1);
            assert!(
                bufs_equal(&score0, &score1, ROWS * POSITIONS * 4),
                "paged {} index_score matches flat bit-for-bit across {NPAGES} pages",
                FORMS[form as usize],
            );
        }

        let mut ix = IndexParams {
            pos: (POSITIONS - ROWS) as u32,
            ratio: 1,
            stride: POSITIONS as u32,
            cand: 0,
            packed: 0,
            page_shift: 0,
            slice_off: 0,
        };
        let mut packed_ix = IndexParams { packed: 1, ..ix };
        let mut paged_packed = IndexParams {
            page_shift: PAGE_SHIFT,
            slice_off: PACKED_OFF as u64,
            ..packed_ix
        };
        for spread in 0..3 {
            if spread != 0 {
                let cand_s =
                    core::slice::from_raw_parts_mut(bufs.cand.ptr.cast::<u32>(), ROWS * WORDS);
                for r in 0..ROWS {
                    let bits = &mut cand_s[r * WORDS..(r + 1) * WORDS];
                    bits.fill(0);
                    let nb = ((ix.pos as usize) + r + 1).div_ceil(8);
                    for b in 0..nb {
                        let pick = if spread == 1 {
                            b % 4 == r % 4
                        } else {
                            (b / 64) % 4 == r % 4
                        };
                        if pick {
                            bits[b / 32] |= 1u32 << (b % 32);
                        }
                    }
                }
            }
            let cand_words = if spread != 0 { WORDS as u32 } else { 0 };
            ix.cand = cand_words;
            packed_ix.cand = cand_words;
            paged_packed.cand = cand_words;
            let _ = bufs.run(scored, &keys, ix, ROWS as u32, &score1, 1);
            let all = IndexParams { cand: 0, ..ix };
            let before = bufs.run(every, &keys, all, ROWS as u32, &score0, 4);
            let bf16 = bufs.run(scored, &keys, ix, ROWS as u32, &score1, 4);
            let packed_us = bufs.run(scored, &packed, packed_ix, ROWS as u32, &score1, 4);
            let paged_us = bufs.run(scored, &page_addrs, paged_packed, ROWS as u32, &score1, 4);
            let after = bufs.run(every, &keys, all, ROWS as u32, &score0, 4);
            let label = match spread {
                0 => "no candidates",
                1 => "a quarter of the blocks, spread",
                _ => "a quarter of the blocks, in runs of 64",
            };
            println!(
                "index scores of {ROWS} rows over {POSITIONS} positions, {label}: every position {before:.0} / {after:.0} us, scored {bf16:.0} us BF16, {packed_us:.0} us packed flat, {paged_us:.0} us packed paged"
            );
        }

        free_all(&mut pages);
        free_all(&mut [
            page_addrs, bufs.q, bufs.w, bufs.cs, bufs.cand, keys, packed, score0, score1,
        ]);
        gpu_commit_residency(gpu);
        memory_free(memory);
    }
}

/// Verifies stable selection against a position-ordered CPU reference, including ties and masks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_index_selection() {
    /// The last test crosses the threshold for candidate pruning.
    const MAX: usize = 32_768;
    /// Each mask word covers 32 blocks of eight positions.
    const WORDS: usize = MAX / 256;
    /// Maximum number of selected positions per query.
    const PICKS: usize = 512;
    /// Number of retained candidate blocks, including the newest block.
    const BLOCKS: usize = 2048;
    // SAFETY: Each submission finishes before any bound buffer is read, changed or freed.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_library(None);
        let select = gpu_find_kernel(gpu, c"index_topk".as_ptr());
        let prune = gpu_find_kernel(gpu, c"cand_topk".as_ptr());
        let scores = gpu_alloc(gpu, slot, MAX * size_of::<f32>());
        let mask = gpu_alloc(gpu, slot, WORDS * size_of::<u32>());
        let ids = gpu_alloc(gpu, slot, (PICKS + 1) * size_of::<u32>());
        // Discrete signed scores exercise ties across SIMD group boundaries.
        let mut rng = Lcg::new(0x4728a3);
        // A query at the first position of a ratio-two layer has no compressed keys.
        for (pos, ratio) in [
            (0, 2),
            (0, 1),
            (PICKS - 2, 1),
            (PICKS - 1, 1),
            (PICKS, 1),
            (2 * PICKS, 2),
            (2 * PICKS + 1, 2),
            (1024, 1),
            (11_258, 1),
            (MAX - 4, 1),
        ] {
            let n = (pos + 1) / ratio;
            for tied in [false, true] {
                let data: Vec<_> = (0..n)
                    .map(|_| {
                        if tied {
                            0.0
                        } else {
                            (rng.next_u32() % 113) as f32 - 56.0
                        }
                    })
                    .collect();
                ptr::copy_nonoverlapping(data.as_ptr(), scores.ptr.cast::<f32>(), n);
                let prune_blocks = n > BLOCKS * 8;
                let ix = IndexParams {
                    pos: pos as u32,
                    ratio: ratio as u32,
                    stride: MAX as u32,
                    cand: if prune_blocks { WORDS as u32 } else { 0 },
                    packed: 0,
                    page_shift: 0,
                    slice_off: 0,
                };
                let mut cmd = gpu_begin(gpu);
                if prune_blocks {
                    gpu_select_kernel(&raw mut cmd, prune);
                    gpu_bind_buffer(&raw mut cmd, 0, &raw const scores, 0);
                    gpu_bind_buffer(&raw mut cmd, 1, &raw const mask, 0);
                    gpu_copy_bytes(
                        &raw mut cmd,
                        2,
                        (&raw const ix).cast(),
                        size_of::<IndexParams>(),
                    );
                    gpu_run_kernel(&raw mut cmd, 1, 1, 1, 1024, 1, 1);
                }
                gpu_select_kernel(&raw mut cmd, select);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const scores, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const ids, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    2,
                    (&raw const ix).cast(),
                    size_of::<IndexParams>(),
                );
                gpu_bind_buffer(&raw mut cmd, 3, &raw const mask, 0);
                gpu_run_kernel(&raw mut cmd, 1, 1, 1, 1024, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
                let mut expected: Vec<_> = (0..n).collect();
                // Block selection keeps ties. Position selection uses the earliest tied indices.
                if prune_blocks {
                    let mut maxima: Vec<_> = data
                        .chunks(8)
                        .map(|chunk| chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                        .collect();
                    *maxima.last_mut().unwrap() = f32::INFINITY;
                    let mut ranked = maxima.clone();
                    ranked.sort_by(|a, b| b.total_cmp(a));
                    let cutoff = ranked[BLOCKS - 1];
                    let mut words = [0u32; WORDS];
                    for (i, &max) in maxima.iter().enumerate() {
                        if max >= cutoff {
                            words[i / 32] |= 1 << (i % 32);
                        }
                    }
                    assert_eq!(&mask.as_slice::<u32>()[..WORDS], &words);
                    expected.retain(|i| maxima[i / 8] >= cutoff);
                }
                expected.sort_by(|&i, &j| data[j].total_cmp(&data[i]));
                expected.truncate(PICKS);
                expected.sort_unstable();
                let got = ids.as_slice::<u32>();
                assert_eq!(got[0] as usize, expected.len());
                assert!(
                    got[1..1 + expected.len()]
                        .iter()
                        .copied()
                        .map(|id| id as usize)
                        .eq(expected),
                    "positions={n}, tied={tied}"
                );
            }
        }
        free_all(&mut [scores, mask, ids]);
        gpu_commit_residency(gpu);
        memory_free(memory);
    }
}

/// Shared GPU buffers used by `gpu_prompt_attention` dispatches.
struct PromptAttBufs {
    /// Compiled GPU handle.
    gpu: *mut Gpu,
    /// Query BF16 matrix (`ROWS * 32768`).
    qb: Buf,
    /// Sliding-window key/value ring (`(ROWS + 128) * 512` BF16).
    win: Buf,
    /// Selected compressed row indices (`ROWS * 513` `i32`).
    sel: Buf,
    /// Attention sink logits (`64` FP32).
    sink: Buf,
}

impl PromptAttBufs {
    /// Dispatches prompt attention kernel over `rows` rows `repeat` times and returns average microseconds.
    unsafe fn run(
        &self,
        kernel: c_int,
        comp: &Buf,
        at: AttParams,
        rows: u32,
        out: &Buf,
        repeat: u32,
    ) -> f64 {
        // SAFETY: All bound GPU buffers live for `&self` and remain untouched until `gpu_sync`.
        unsafe {
            let before = gpu_times(self.gpu).busy_seconds;
            let mut cmd = gpu_begin(self.gpu);
            gpu_select_kernel(&raw mut cmd, kernel);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const self.qb, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const self.win, 0);
            gpu_bind_buffer(&raw mut cmd, 2, comp, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const self.sel, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const self.sink, 0);
            gpu_bind_buffer(&raw mut cmd, 5, out, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                6,
                (&raw const at).cast::<c_void>(),
                size_of::<AttParams>(),
            );
            for _ in 0..repeat {
                gpu_run_kernel(&raw mut cmd, 2, rows, 1, 256, 1, 1);
            }
            gpu_commit(&raw mut cmd);
            gpu_sync(self.gpu);
            (gpu_times(self.gpu).busy_seconds - before) * 1e6 / f64::from(repeat)
        }
    }

    /// Populates ascending selected compressed row indices for `rows` queries using `count_fn`.
    unsafe fn select_rows(&self, rows: usize, count_fn: fn(usize) -> usize, rng: &mut Lcg) {
        // SAFETY: `self.sel` holds at least `rows * 513` `i32` entries.
        let sel =
            unsafe { core::slice::from_raw_parts_mut(self.sel.ptr.cast::<i32>(), rows * 513) };
        for r in 0..rows {
            let n = count_fn(r);
            let mut at = (rng.next_u32() % 7) as i32;
            sel[r * 513] = n as i32;
            for slot in &mut sel[r * 513 + 1..r * 513 + 1 + n] {
                *slot = at;
                at += 1 + (rng.next_u32() % 15) as i32;
            }
        }
    }
}

/// Tests `attend_m` and paged decode attention (`attend_scores`/`values`/`combine`) bit-for-bit against reference.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_prompt_attention() {
    /// Reference Metal prompt attention kernel staging one 128-element slice at a time.
    const REFERENCE: &str = r#"
kernel void attend_m_reference(
    device const bfloat *qb [[buffer(0)]],
    device const bfloat *ring [[buffer(1)]],
    device const uchar *comp [[buffer(2)]], device const int *sel [[buffer(3)]],
    device const float *sink [[buffer(4)]], device float *o [[buffer(5)]],
    constant Att &at [[buffer(6)]], uint2 gr [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat kv[32 * 128], ps[32 * 32];
  threadgroup float ss[32 * 32], mx[32], sum[32], rescale[32];
  threadgroup uint rows[640];
  uint h0 = gr.x * 32, pos = at.win.pos + gr.y;
  o += gr.y * 32768, sel += gr.y * 513 + 1;
  uint lo = max(pos >= 127 ? pos - 127 : 0u, at.first);
  uint nwin = pos + 1 - lo, ncomp = at.comp_rows ? uint(sel[-1]) : 0,
       n = nwin + ncomp;
  for (uint r = t; r < n; r += 256)
    rows[r] =
        r < nwin ? win_row(lo + r, at.win) : 0x80000000u | uint(sel[r - nwin]);
  if (t < 32) mx[t] = -1e30f, sum[t] = 0;
  constexpr auto sdesc =
      matmul2d_descriptor(32, 32, 128, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto odesc =
      matmul2d_descriptor(32, 128, 32, false, false, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<sdesc, execution_simdgroups<8>> sop;
  matmul2d<odesc, execution_simdgroups<8>> oop;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
      (device bfloat *)qb + gr.y * 32768 + h0 * 512,
      dextents<int32_t, 2>(512, 32));
  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tk(
      kv, extents<int32_t, 128, 32>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline> tp(
      ps, extents<int32_t, 32, 32>());
  auto acc0 = oop.get_destination_cooperative_tensor<decltype(tp), decltype(tk),
                                                     float>();
  auto acc1 = oop.get_destination_cooperative_tensor<decltype(tp), decltype(tk),
                                                     float>();
  auto acc2 = oop.get_destination_cooperative_tensor<decltype(tp), decltype(tk),
                                                     float>();
  auto acc3 = oop.get_destination_cooperative_tensor<decltype(tp), decltype(tk),
                                                     float>();
  for (uint16_t i = 0; i < acc0.get_capacity(); i++)
    if (acc0.is_valid_element(i)) acc0[i] = acc1[i] = acc2[i] = acc3[i] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Keys kc = keys_load(ring, comp, 0, rows, 0, n, 0, t);
  for (uint r0 = 0; r0 < n; r0 += 32) {
    auto sc = sop.get_destination_cooperative_tensor<decltype(tq.slice(0, 0)),
                                                     decltype(tk), float>();
    for (uint16_t i = 0; i < sc.get_capacity(); i++)
      if (sc.is_valid_element(i)) sc[i] = 0;
    for (uint ds = 0; ds < 4; ds++) {
      keys_store(kv, kc, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      kc = keys_load(ring, comp, 0, rows, r0, n, (ds + 1) % 4, t);
      auto qd = tq.slice(ds * 128, 0);
      sop.run(qd, tk, sc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < sc.get_capacity(); i++)
      if (sc.is_valid_element(i)) {
        auto a = sc.get_multidimensional_index(i);
        ss[a[1] * 32 + a[0]] =
            r0 + a[0] < n ? sc[i] * 0.044194173824159216f : -INFINITY;
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32) {
      float m = mx[t];
      for (uint j = 0; j < 32; j++) m = max(m, ss[t * 32 + j]);
      float f = exp(mx[t] - m), s2 = sum[t] * f;
      for (uint j = 0; j < 32; j++) {
        float e = exp(ss[t * 32 + j] - m);
        s2 += e;
        ps[t * 32 + j] = bfloat(e);
      }
      mx[t] = m, sum[t] = s2, rescale[t] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < acc0.get_capacity(); i++)
      if (acc0.is_valid_element(i)) {
        float f = rescale[acc0.get_multidimensional_index(i)[1]];
        acc0[i] *= f, acc1[i] *= f, acc2[i] *= f, acc3[i] *= f;
      }
    for (uint ds = 0; ds < 4; ds++) {
      keys_store(kv, kc, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (ds < 3)
        kc = keys_load(ring, comp, 0, rows, r0, n, ds + 1, t);
      else if (r0 + 32 < n)
        kc = keys_load(ring, comp, 0, rows, r0 + 32, n, 0, t);
      if (ds == 0)
        oop.run(tp, tk, acc0);
      else if (ds == 1)
        oop.run(tp, tk, acc1);
      else if (ds == 2)
        oop.run(tp, tk, acc2);
      else
        oop.run(tp, tk, acc3);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint16_t i = 0; i < acc0.get_capacity(); i++)
    if (acc0.is_valid_element(i)) {
      auto a = acc0.get_multidimensional_index(i);
      uint h = a[1], d = a[0];
      float den = sum[h] + exp(sink[h0 + h] - mx[h]);
      device float *out = o + (h0 + h) * 512 + d;
      out[0] = bf(acc0[i] / den), out[128] = bf(acc1[i] / den),
      out[256] = bf(acc2[i] / den), out[384] = bf(acc3[i] / den);
    }
}
"#;
    /// Maximum query rows tested and timed.
    const ROWS: usize = 512;
    /// Total compressed key rows.
    const COMP: usize = 8192;
    /// Packed compressed row byte size (256 code bytes + 32 E4M3 scale bytes).
    const ROW_BYTES: usize = 288;
    /// Byte offset of E4M3 scales inside one packed row.
    const SCALES: usize = 256;
    /// Display labels for BF16 and packed row formats.
    const FORMS: [&str; 2] = ["BF16", "packed"];
    /// Compressed rows stored per KV page.
    const PAGE_ROWS: usize = 256;
    /// Log2 of `PAGE_ROWS`.
    const PAGE_SHIFT: u32 = 8;
    /// Total KV pages covering `COMP`.
    const NPAGES: usize = COMP / PAGE_ROWS;
    /// Byte offset of the BF16 slice inside each page.
    const BF16_OFF: usize = 512;
    /// Byte offset of the packed slice inside each page.
    const PACKED_OFF: usize = BF16_OFF + PAGE_ROWS * 512 * 2;
    /// Total byte size of one page buffer.
    const PAGE_BYTES: usize = PACKED_OFF + PAGE_ROWS * ROW_BYTES;

    /// Returns 512 selected rows for every query.
    const fn count_all(_r: usize) -> usize {
        512
    }
    /// Returns zero selected rows for every query.
    const fn count_none(_r: usize) -> usize {
        0
    }
    /// Returns varied counts spanning `0..=512`.
    const fn count_varied(r: usize) -> usize {
        (r * 37) % 513
    }
    /// Returns between 100 and 159 selected rows.
    const fn count_few(r: usize) -> usize {
        100 + r % 60
    }

    /// One prompt-attention verification case descriptor.
    struct Case {
        /// Human-readable case label.
        name: &'static str,
        /// Starting query position.
        pos: u32,
        /// First visible window position.
        first: u32,
        /// Non-zero when compressed rows are attended.
        comp: u32,
        /// Row-selection count generator.
        count: fn(usize) -> usize,
        /// Number of query rows evaluated.
        rows: usize,
    }

    // SAFETY: All GPU buffers are freed and residency updated before `memory_free`.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_library(Some(REFERENCE));
        let mut rng = Lcg::new(2_463_534_242);

        let before_k = gpu_find_kernel(gpu, c"attend_m_reference".as_ptr());
        let now_k = gpu_find_kernel(gpu, c"attend_m".as_ptr());
        let bufs = PromptAttBufs {
            gpu,
            qb: gpu_alloc(gpu, slot, ROWS * 32_768 * 2),
            win: gpu_alloc(gpu, slot, (ROWS + 128) * 512 * 2),
            sel: gpu_alloc(gpu, slot, ROWS * 513 * 4),
            sink: gpu_alloc(gpu, slot, 64 * 4),
        };
        let keys = gpu_alloc(gpu, slot, COMP * 512 * 2);
        let packed = gpu_alloc(gpu, slot, COMP * ROW_BYTES);
        let out0 = gpu_alloc(gpu, slot, ROWS * 32_768 * 4);
        let out1 = gpu_alloc(gpu, slot, ROWS * 32_768 * 4);

        {
            let qb_s = core::slice::from_raw_parts_mut(bufs.qb.ptr.cast::<u16>(), ROWS * 32_768);
            for slot_q in qb_s {
                *slot_q = bf16_trunc((((rng.next_u32() >> 27) as i32 - 16) as f32) / 16.0);
            }
            let win_s =
                core::slice::from_raw_parts_mut(bufs.win.ptr.cast::<u16>(), (ROWS + 128) * 512);
            for slot_w in win_s {
                *slot_w = bf16_trunc((((rng.next_u32() >> 27) as i32 - 16) as f32) / 16.0);
            }
            let packed_s = core::slice::from_raw_parts_mut(packed.ptr, COMP * ROW_BYTES);
            let keys_s = core::slice::from_raw_parts_mut(keys.ptr.cast::<u16>(), COMP * 512);
            for r in 0..COMP {
                let row = &mut packed_s[r * ROW_BYTES..(r + 1) * ROW_BYTES];
                for byte in &mut row[..SCALES] {
                    *byte = (rng.next_u32() >> 24) as u8;
                }
                for byte in &mut row[SCALES..SCALES + 512 / 16] {
                    let exp = 4 + (rng.next_u32() % 6);
                    let mant = rng.next_u32() % 8;
                    *byte = ((exp << 3) | mant) as u8;
                }
                let dst = &mut keys_s[r * 512..(r + 1) * 512];
                for (i, slot_k) in dst.iter_mut().enumerate() {
                    let code = (row[i / 2] >> ((i % 2) * 4)) & 15;
                    *slot_k = bf16_trunc(decode_e2m1(code) * decode_e4m3(row[SCALES + i / 16]));
                }
            }
            let sink_s = core::slice::from_raw_parts_mut(bufs.sink.ptr.cast::<f32>(), 64);
            for slot_s in sink_s {
                *slot_s = ((rng.next_u32() >> 8) as f32) / ((1u32 << 22) as f32) - 2.0;
            }
        }

        let cases = [
            Case {
                name: "a full window and 512 selected rows",
                pos: 5_000,
                first: 0,
                comp: 1,
                count: count_all,
                rows: 96,
            },
            Case {
                name: "the first positions, no compressed rows",
                pos: 0,
                first: 0,
                comp: 0,
                count: count_none,
                rows: 200,
            },
            Case {
                name: "0 to 512 selected rows",
                pos: 300,
                first: 0,
                comp: 1,
                count: count_varied,
                rows: 96,
            },
            Case {
                name: "a window cut short, 100 to 159 selected rows",
                pos: 5_000,
                first: 4_990,
                comp: 1,
                count: count_few,
                rows: 96,
            },
        ];

        for form in 0u32..2u32 {
            let comp_buf = if form != 0 { &packed } else { &keys };
            for case in &cases {
                let base = case.pos.saturating_sub(127);
                let at = AttParams {
                    win: WinParams {
                        pos: case.pos,
                        base,
                        modulus: 1u32 << 30,
                    },
                    first: case.first,
                    comp_rows: case.comp,
                    packed: form,
                    slice_off: 0,
                    page_shift: 0,
                    pad: 0,
                };
                bufs.select_rows(case.rows, case.count, &mut rng);
                ptr::write_bytes(out0.ptr, 0xa5, out0.size);
                ptr::write_bytes(out1.ptr, 0xa5, out1.size);
                let _ = bufs.run(before_k, &keys, at, case.rows as u32, &out0, 1);
                let _ = bufs.run(now_k, comp_buf, at, case.rows as u32, &out1, 1);

                let count = case.rows * 32_768;
                let a = core::slice::from_raw_parts(out0.ptr.cast::<f32>(), count);
                let b = core::slice::from_raw_parts(out1.ptr.cast::<f32>(), count);
                let mut nonzero = 0usize;
                let mut finite = true;
                let mut same = true;
                for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                    if va.to_bits() != vb.to_bits() {
                        same = false;
                        println!(
                            "row {}, head {}, column {}: {vb:e} against {va:e}",
                            i / 32_768,
                            (i % 32_768) / 512,
                            i % 512,
                        );
                        break;
                    }
                    if !va.is_finite() {
                        finite = false;
                        break;
                    }
                    if va != 0.0 {
                        nonzero += 1;
                    }
                }
                assert!(
                    same && finite && nonzero >= count / 2,
                    "{} rows, {}: {count} outputs are equal, finite, and mostly nonzero",
                    FORMS[form as usize],
                    case.name,
                );
            }
        }

        let mut pages = [Buf::default(); NPAGES];
        let page_addrs = gpu_alloc(gpu, slot, NPAGES * size_of::<u64>());
        for (p, page) in pages.iter_mut().enumerate() {
            *page = gpu_alloc(gpu, slot, PAGE_BYTES);
            gpu_set_resident(page, 1);
            ptr::copy_nonoverlapping(
                keys.ptr.add(p * PAGE_ROWS * 512 * 2),
                page.ptr.add(BF16_OFF),
                PAGE_ROWS * 512 * 2,
            );
            ptr::copy_nonoverlapping(
                packed.ptr.add(p * PAGE_ROWS * ROW_BYTES),
                page.ptr.add(PACKED_OFF),
                PAGE_ROWS * ROW_BYTES,
            );
            *page_addrs.ptr.cast::<u64>().add(p) = page.address + u64::from(page.off);
        }
        gpu_commit_residency(gpu);

        let k_scores = gpu_find_kernel(gpu, c"attend_scores".as_ptr());
        let k_values = gpu_find_kernel(gpu, c"attend_values".as_ptr());
        let k_combine = gpu_find_kernel(gpu, c"attend_combine".as_ptr());
        let q_f32 = gpu_alloc(gpu, slot, 32_768 * 4);
        let cs_buf = gpu_alloc(gpu, slot, 6_000 * 32 * 8);
        let asc = gpu_alloc(gpu, slot, 64 * 640 * 4);
        let amax = gpu_alloc(gpu, slot, 10 * 64 * 4);
        let apart = gpu_alloc(gpu, slot, 10 * 64 * 514 * 4);
        {
            let q_s = core::slice::from_raw_parts_mut(q_f32.ptr.cast::<f32>(), 32_768);
            for slot_q in q_s {
                *slot_q = (((rng.next_u32() >> 27) as i32 - 16) as f32) / 16.0;
            }
            let cs_s = core::slice::from_raw_parts_mut(cs_buf.ptr.cast::<f32>(), 6_000 * 32 * 2);
            for p in 0..6_000usize {
                for i in 0..32usize {
                    let angle = (p as f32) * (10_000.0_f32).powf(-(i as f32) / 32.0);
                    let base = (p * 32 + i) * 2;
                    cs_s[base] = angle.cos();
                    cs_s[base + 1] = angle.sin();
                }
            }
        }

        bufs.select_rows(96, count_all, &mut rng);
        for form in 0u32..2u32 {
            let pos = 5_000u32;
            let flat = AttParams {
                win: WinParams {
                    pos,
                    base: pos - 127,
                    modulus: 1u32 << 30,
                },
                first: 0,
                comp_rows: 1,
                packed: form,
                slice_off: 0,
                page_shift: 0,
                pad: 0,
            };
            let paged = AttParams {
                slice_off: if form != 0 {
                    PACKED_OFF as u64
                } else {
                    BF16_OFF as u64
                },
                page_shift: PAGE_SHIFT,
                ..flat
            };
            ptr::write_bytes(out0.ptr, 0xa5, out0.size);
            ptr::write_bytes(out1.ptr, 0xa5, out1.size);
            let _ = bufs.run(
                now_k,
                if form != 0 { &packed } else { &keys },
                flat,
                96,
                &out0,
                1,
            );
            let _ = bufs.run(now_k, &page_addrs, paged, 96, &out1, 1);
            assert!(
                bufs_equal(&out0, &out1, 96 * 32_768 * 4),
                "paged {} attend_m matches flat bit-for-bit across {NPAGES} pages",
                FORMS[form as usize],
            );

            for mode in 0..2 {
                let da = if mode == 0 { flat } else { paged };
                let cbuf = if mode == 0 {
                    if form != 0 { &packed } else { &keys }
                } else {
                    &page_addrs
                };
                let dst = if mode == 0 { &out0 } else { &out1 };
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_scores);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const q_f32, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const bufs.win, 0);
                gpu_bind_buffer(&raw mut cmd, 2, cbuf, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const bufs.sel, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const cs_buf, 0);
                gpu_bind_buffer(&raw mut cmd, 5, &raw const asc, 0);
                gpu_bind_buffer(&raw mut cmd, 6, &raw const amax, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    7,
                    (&raw const da).cast::<c_void>(),
                    size_of::<AttParams>(),
                );
                gpu_run_kernel(&raw mut cmd, 16, 5, 1, 512, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_values);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const bufs.win, 0);
                gpu_bind_buffer(&raw mut cmd, 1, cbuf, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const bufs.sel, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const asc, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const amax, 0);
                gpu_bind_buffer(&raw mut cmd, 5, &raw const apart, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    6,
                    (&raw const da).cast::<c_void>(),
                    size_of::<AttParams>(),
                );
                gpu_run_kernel(&raw mut cmd, 8, 5, 1, 512, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_combine);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const apart, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const amax, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const bufs.sink, 0);
                gpu_bind_buffer(&raw mut cmd, 3, dst, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const bufs.sel, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const da).cast::<c_void>(),
                    size_of::<AttParams>(),
                );
                gpu_run_kernel(&raw mut cmd, 64, 2, 1, 128, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }
            assert!(
                bufs_equal(&out0, &out1, 32_768 * 4),
                "paged {} decode attention matches flat bit-for-bit across {NPAGES} pages",
                FORMS[form as usize],
            );
        }

        let at = AttParams {
            win: WinParams {
                pos: 20_000,
                base: 20_000 - 127,
                modulus: 1u32 << 30,
            },
            first: 0,
            comp_rows: 1,
            packed: 0,
            slice_off: 0,
            page_shift: 0,
            pad: 0,
        };
        let packed_at = AttParams { packed: 1, ..at };
        let paged_packed = AttParams {
            slice_off: PACKED_OFF as u64,
            page_shift: PAGE_SHIFT,
            ..packed_at
        };
        bufs.select_rows(ROWS, count_all, &mut rng);
        let _ = bufs.run(now_k, &keys, at, ROWS as u32, &out1, 1);
        let first = bufs.run(before_k, &keys, at, ROWS as u32, &out0, 4);
        let bf16_us = bufs.run(now_k, &keys, at, ROWS as u32, &out1, 4);
        let packed_us = bufs.run(now_k, &packed, packed_at, ROWS as u32, &out1, 4);
        let paged_us = bufs.run(now_k, &page_addrs, paged_packed, ROWS as u32, &out1, 4);
        let last = bufs.run(before_k, &keys, at, ROWS as u32, &out0, 4);
        println!(
            "prompt attention of {ROWS} rows over 640 keys: a slice at a time {first:.0} / {last:.0} us, BF16 {bf16_us:.0} us, packed flat {packed_us:.0} us, packed paged {paged_us:.0} us"
        );

        free_all(&mut pages);
        free_all(&mut [
            page_addrs, q_f32, cs_buf, asc, amax, apart, bufs.qb, bufs.win, bufs.sel, bufs.sink,
            keys, packed, out0, out1,
        ]);
        gpu_commit_residency(gpu);
        memory_free(memory);
    }
}

/// Model hidden dimension for DeepSeek-V4.1-Flash decode tests.
const DS_DIM: u32 = 5120;
/// Routed expert intermediate dimension for DeepSeek-V4.1-Flash.
const DS_INTER: u32 = 2304;
/// Attention head count for DeepSeek-V4.1-Flash.
const DS_HEADS: u32 = 64;
/// Per-head dimension for DeepSeek-V4.1-Flash.
const DS_HEAD_DIM: u32 = 512;
/// Hyper-connection stream multiplier.
const DS_HC: u32 = 4;
/// Routed experts selected per token row.
const DS_TOPK: u32 = 6;
/// Synthetic routed expert table count.
const DS_NUM_EXPERTS: u32 = 16;
/// Sliding window ring capacity in positions.
const DS_RING: u32 = 128;
/// Attention score reduction chunk size.
const DS_ATT_CHUNK: u32 = 64;
/// Total attention key rows (`128` window + `512` compressed).
const DS_ATT_ROWS: u32 = 640;
/// Maximum batch row count tested by multi-row decode kernels.
const DS_MAX_M: u32 = 8;
/// Byte length of E2M1 codes for one MXFP4 expert (3 matrices).
const DS_FP4_W_BYTES: usize = (3 * DS_INTER * DS_DIM / 2) as usize;
/// Byte length of E8M0 scales for one MXFP4 expert (3 matrices).
const DS_FP4_S_BYTES: usize = (3 * DS_INTER * DS_DIM / 32) as usize;

/// Tests `mvm_fp8`, `mvm_fp8_8`, 3-way fused variants, and `mvm_bf16` against one-row kernels.
unsafe fn check_ds_mvm(gpu: *mut Gpu, slot: *mut MemorySlot, rng: &mut Lcg) {
    /// Output row count for matrix-vector parity checks.
    const N: u32 = 512;
    /// Input column count for matrix-vector parity checks.
    const K: u32 = 1024;

    // SAFETY: All GPU buffers are freed before returning.
    unsafe {
        let k_mv_fp8 = gpu_find_kernel(gpu, c"mv_fp8".as_ptr());
        let k_mv_fp8_3 = gpu_find_kernel(gpu, c"mv_fp8_3".as_ptr());
        let k_mvm_fp8 = gpu_find_kernel(gpu, c"mvm_fp8".as_ptr());
        let k_mvm_fp8_3 = gpu_find_kernel(gpu, c"mvm_fp8_3".as_ptr());
        let k_mvm_fp8_8 = gpu_find_kernel(gpu, c"mvm_fp8_8".as_ptr());
        let k_mvm_fp8_8_3 = gpu_find_kernel(gpu, c"mvm_fp8_8_3".as_ptr());
        let k_mv_bf16 = gpu_find_kernel(gpu, c"mv_bf16".as_ptr());
        let k_mvm_bf16 = gpu_find_kernel(gpu, c"mvm_bf16".as_ptr());

        let mut w = [Buf::default(); 3];
        let mut s = [Buf::default(); 3];
        for i in 0..3 {
            w[i] = gpu_alloc(gpu, slot, (N as usize) * (K as usize));
            s[i] = gpu_alloc(gpu, slot, ((N / 32) as usize) * ((K / 32) as usize));
            rng.fill_bytes(core::slice::from_raw_parts_mut(w[i].ptr, w[i].size));
            let sp = core::slice::from_raw_parts_mut(s[i].ptr, s[i].size);
            for byte in sp {
                *byte = (122 + rng.next_u32() % 9) as u8;
            }
        }
        let wb = gpu_alloc(gpu, slot, (N as usize) * (K as usize) * 2);
        for slot_wb in
            core::slice::from_raw_parts_mut(wb.ptr.cast::<u16>(), (N as usize) * (K as usize))
        {
            *slot_wb = bf16_trunc(rng.uniform() * 0.5);
        }

        let x = gpu_alloc(
            gpu,
            slot,
            (DS_MAX_M as usize) * (K as usize) * size_of::<f32>(),
        );
        rng.fill_floats(
            core::slice::from_raw_parts_mut(
                x.ptr.cast::<f32>(),
                (DS_MAX_M as usize) * (K as usize),
            ),
            0.5,
        );
        let mut y_ref = [Buf::default(); 3];
        let mut y_got = [Buf::default(); 3];
        for i in 0..3 {
            y_ref[i] = gpu_alloc(
                gpu,
                slot,
                (DS_MAX_M as usize) * (N as usize) * size_of::<f32>(),
            );
            y_got[i] = gpu_alloc(
                gpu,
                slot,
                (DS_MAX_M as usize) * (N as usize) * size_of::<f32>(),
            );
        }

        let ms: [u32; 7] = [2, 3, 4, 5, 6, 7, 8];
        let splits: [u32; 2] = [1, 2];
        for (si, &split) in splits.iter().enumerate() {
            let group_rows = if si != 0 { 128 } else { N };
            let group_k = if si != 0 { 256 } else { 0 };
            let eff_k = if si != 0 { 256 } else { K };
            for &m in &ms {
                ptr::write_bytes(y_ref[0].ptr, 0, y_ref[0].size);
                ptr::write_bytes(y_got[0].ptr, 0, y_got[0].size);
                let mut cmd = gpu_begin(gpu);
                let mv = MvParams {
                    n: N,
                    k: eff_k,
                    group_rows,
                    group_k,
                    round: 1,
                    split,
                };
                let rpt = 32 / split;
                for r in 0..m {
                    gpu_select_kernel(&raw mut cmd, k_mv_fp8);
                    gpu_bind_buffer(&raw mut cmd, 0, &raw const w[0], 0);
                    gpu_bind_buffer(&raw mut cmd, 1, &raw const s[0], 0);
                    gpu_bind_buffer(
                        &raw mut cmd,
                        2,
                        &raw const x,
                        (r as usize) * (K as usize) * 4,
                    );
                    gpu_bind_buffer(
                        &raw mut cmd,
                        3,
                        &raw const y_ref[0],
                        (r as usize) * (N as usize) * 4,
                    );
                    gpu_copy_bytes(
                        &raw mut cmd,
                        4,
                        (&raw const mv).cast::<c_void>(),
                        size_of::<MvParams>(),
                    );
                    gpu_run_kernel(&raw mut cmd, N.div_ceil(rpt), 1, 1, 256, 1, 1);
                }
                let mvm = MvmParams {
                    mv,
                    m,
                    lda: K,
                    ldy: N,
                };
                let km = if m <= 4 { k_mvm_fp8 } else { k_mvm_fp8_8 };
                let rpt_m = (if m <= 4 { 32 } else { 16 }) / split;
                gpu_select_kernel(&raw mut cmd, km);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const w[0], 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const s[0], 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const x, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const y_got[0], 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const mvm).cast::<c_void>(),
                    size_of::<MvmParams>(),
                );
                gpu_run_kernel(&raw mut cmd, N.div_ceil(rpt_m), 1, 1, 256, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
                assert!(
                    bufs_equal(&y_ref[0], &y_got[0], (m as usize) * (N as usize) * 4),
                    "fp8 mvm (m={m}, split={split}, grouped={si}) matches mv_fp8 bit-for-bit"
                );
            }
        }

        let rows3: [[u32; 2]; 3] = [[N, N], [N / 2, N], [N, N]];
        for m in [4u32, 8u32] {
            for i in 0..3 {
                ptr::write_bytes(y_ref[i].ptr, 0, y_ref[i].size);
                ptr::write_bytes(y_got[i].ptr, 0, y_got[i].size);
            }
            let mut cmd = gpu_begin(gpu);
            let mv = MvParams {
                n: N,
                k: K,
                group_rows: N,
                group_k: 0,
                round: 1,
                split: 1,
            };
            for r in 0..m {
                gpu_select_kernel(&raw mut cmd, k_mv_fp8_3);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const w[0], 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const s[0], 0);
                gpu_bind_buffer(
                    &raw mut cmd,
                    2,
                    &raw const x,
                    (r as usize) * (K as usize) * 4,
                );
                gpu_bind_buffer(
                    &raw mut cmd,
                    3,
                    &raw const y_ref[0],
                    (r as usize) * (N as usize) * 4,
                );
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const mv).cast::<c_void>(),
                    size_of::<MvParams>(),
                );
                gpu_bind_buffer(&raw mut cmd, 5, &raw const w[1], 0);
                gpu_bind_buffer(&raw mut cmd, 6, &raw const s[1], 0);
                gpu_bind_buffer(
                    &raw mut cmd,
                    7,
                    &raw const y_ref[1],
                    (r as usize) * (N as usize) * 4,
                );
                gpu_bind_buffer(&raw mut cmd, 8, &raw const w[2], 0);
                gpu_bind_buffer(&raw mut cmd, 9, &raw const s[2], 0);
                gpu_bind_buffer(
                    &raw mut cmd,
                    10,
                    &raw const y_ref[2],
                    (r as usize) * (N as usize) * 4,
                );
                gpu_copy_bytes(
                    &raw mut cmd,
                    11,
                    (&raw const rows3).cast::<c_void>(),
                    size_of::<[[u32; 2]; 3]>(),
                );
                gpu_run_kernel(&raw mut cmd, N / 32, 3, 1, 256, 1, 1);
            }
            let mvm = MvmParams {
                mv,
                m,
                lda: K,
                ldy: N,
            };
            gpu_select_kernel(
                &raw mut cmd,
                if m <= 4 { k_mvm_fp8_3 } else { k_mvm_fp8_8_3 },
            );
            gpu_bind_buffer(&raw mut cmd, 0, &raw const w[0], 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const s[0], 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const x, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const y_got[0], 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const mvm).cast::<c_void>(),
                size_of::<MvmParams>(),
            );
            gpu_bind_buffer(&raw mut cmd, 5, &raw const w[1], 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const s[1], 0);
            gpu_bind_buffer(&raw mut cmd, 7, &raw const y_got[1], 0);
            gpu_bind_buffer(&raw mut cmd, 8, &raw const w[2], 0);
            gpu_bind_buffer(&raw mut cmd, 9, &raw const s[2], 0);
            gpu_bind_buffer(&raw mut cmd, 10, &raw const y_got[2], 0);
            gpu_copy_bytes(
                &raw mut cmd,
                11,
                (&raw const rows3).cast::<c_void>(),
                size_of::<[[u32; 2]; 3]>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                N / if m <= 4 { 32 } else { 16 },
                3,
                1,
                256,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
            let bytes = (m as usize) * (N as usize) * 4;
            let mut eq = true;
            for i in 0..3 {
                eq &= bufs_equal(&y_ref[i], &y_got[i], bytes);
            }
            assert!(eq, "3-way fp8 mvm (m={m}) matches mv_fp8_3 bit-for-bit");
        }

        for m in [2u32, 4u32, 8u32] {
            ptr::write_bytes(y_ref[0].ptr, 0, y_ref[0].size);
            ptr::write_bytes(y_got[0].ptr, 0, y_got[0].size);
            let mut cmd = gpu_begin(gpu);
            let mv = MvParams {
                n: N,
                k: K,
                group_rows: N,
                group_k: 0,
                round: 0,
                split: 2,
            };
            for r in 0..m {
                gpu_select_kernel(&raw mut cmd, k_mv_bf16);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const wb, 0);
                gpu_bind_buffer(
                    &raw mut cmd,
                    2,
                    &raw const x,
                    (r as usize) * (K as usize) * 4,
                );
                gpu_bind_buffer(
                    &raw mut cmd,
                    3,
                    &raw const y_ref[0],
                    (r as usize) * (N as usize) * 4,
                );
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const mv).cast::<c_void>(),
                    size_of::<MvParams>(),
                );
                gpu_run_kernel(&raw mut cmd, N / 16, 1, 1, 256, 1, 1);
            }
            let mvm = MvmParams {
                mv,
                m,
                lda: K,
                ldy: N,
            };
            gpu_select_kernel(&raw mut cmd, k_mvm_bf16);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const wb, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const x, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const y_got[0], 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const mvm).cast::<c_void>(),
                size_of::<MvmParams>(),
            );
            gpu_run_kernel(&raw mut cmd, N / 16, 1, 1, 256, 1, 1);
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
            assert!(
                bufs_equal(&y_ref[0], &y_got[0], (m as usize) * (N as usize) * 4),
                "bf16 mvm (m={m}) matches mv_bf16 bit-for-bit"
            );
        }

        free_all(&mut w);
        free_all(&mut s);
        free_all(&mut y_ref);
        free_all(&mut y_got);
        free_all(&mut [wb, x]);
    }
}

/// Builds a row's host-sorted `ExpertEntry` array matching GPU `resolve_experts_row`.
fn sort_expert_entries(
    ids: &[i32; DS_TOPK as usize],
    wts: &[f32; DS_TOPK as usize],
    addrs: &[LayerExpertAddr],
) -> [ExpertEntry; DS_TOPK as usize] {
    let mut pairs = [(0i32, 0.0_f32); DS_TOPK as usize];
    for k in 0..(DS_TOPK as usize) {
        pairs[k] = (ids[k], wts[k]);
    }
    for i in 1..(DS_TOPK as usize) {
        let mut j = i;
        while j > 0 && pairs[j - 1].0 > pairs[j].0 {
            pairs.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut out = [ExpertEntry {
        p: [0; 2],
        reserved: 0,
        weight: 0.0,
        pad: 0.0,
    }; DS_TOPK as usize];
    for (dst, &(id, weight)) in out.iter_mut().zip(pairs.iter()) {
        let a = &addrs[id as usize];
        *dst = ExpertEntry {
            p: a.p,
            reserved: 0,
            weight,
            pad: 0.0,
        };
    }
    out
}

/// Tests GPU expert group resolution and grouped MXFP4 kernels against single-row kernels.
unsafe fn check_ds_grouped_experts(gpu: *mut Gpu, slot: *mut MemorySlot, rng: &mut Lcg) {
    /// Batch row count producing group sizes 1, 2, 3, 4, and split 4+1.
    const M: u32 = 6;
    /// Fixed routing ids covering group counts 1..=5 across 16 experts.
    const ROUTE_IDS: [[i32; DS_TOPK as usize]; M as usize] = [
        [12, 3, 0, 7, 1, 9],
        [0, 1, 2, 4, 5, 6],
        [0, 1, 3, 8, 10, 11],
        [0, 1, 3, 13, 14, 15],
        [0, 2, 3, 7, 9, 11],
        [1, 2, 4, 6, 8, 12],
    ];

    // SAFETY: All GPU buffers are freed and residency updated before returning.
    unsafe {
        let k_moe_up = gpu_find_kernel(gpu, c"moe_up".as_ptr());
        let k_moe_down = gpu_find_kernel(gpu, c"moe_down".as_ptr());
        let k_moe_up_g = gpu_find_kernel(gpu, c"moe_up_g".as_ptr());
        let k_moe_down_g = gpu_find_kernel(gpu, c"moe_down_g".as_ptr());
        let k_parts_m = gpu_find_kernel(gpu, c"moe_parts_m".as_ptr());
        let k_res_row = gpu_find_kernel(gpu, c"resolve_experts_row".as_ptr());
        let k_res_grp = gpu_find_kernel(gpu, c"resolve_expert_groups".as_ptr());

        let mut fp4_ex = [Buf::default(); 2];
        for expert in &mut fp4_ex {
            *expert = gpu_alloc(gpu, slot, DS_FP4_W_BYTES + DS_FP4_S_BYTES);
            gpu_set_resident(&raw const *expert, 1);
            rng.fill_bytes(core::slice::from_raw_parts_mut(expert.ptr, DS_FP4_W_BYTES));
            let sp =
                core::slice::from_raw_parts_mut(expert.ptr.add(DS_FP4_W_BYTES), DS_FP4_S_BYTES);
            for byte in sp {
                *byte = (122 + rng.next_u32() % 5) as u8;
            }
        }
        gpu_commit_residency(gpu);

        let addrs_fp4 = gpu_alloc(
            gpu,
            slot,
            (DS_NUM_EXPERTS as usize) * size_of::<LayerExpertAddr>(),
        );
        {
            let fp4_tab = core::slice::from_raw_parts_mut(
                addrs_fp4.ptr.cast::<LayerExpertAddr>(),
                DS_NUM_EXPERTS as usize,
            );
            for (e, addr) in fp4_tab.iter_mut().enumerate() {
                let k = e & 1;
                *addr = LayerExpertAddr {
                    p: [fp4_ex[k].address, fp4_ex[k].address + DS_FP4_W_BYTES as u64],
                    reserved: 0,
                    pad: 0,
                };
            }
        }

        let rt = gpu_alloc(gpu, slot, (M as usize) * 16 * size_of::<i32>());
        let fast_rt = gpu_alloc(gpu, slot, (M as usize) * 16 * size_of::<i32>());
        for (r, row_ids) in ROUTE_IDS.iter().enumerate() {
            let ri = rt.ptr.cast::<i32>().add(r * 16);
            let rw = rt.ptr.cast::<f32>().add(r * 16 + 8);
            for (k, &id) in row_ids.iter().enumerate() {
                *ri.add(k) = id;
                *rw.add(k) = 0.1 + 0.05 * ((k + r) as f32);
            }
        }

        let m_us = M as usize;
        let dim_us = DS_DIM as usize;
        let inter_us = DS_INTER as usize;
        let hc_us = DS_HC as usize;
        let topk_us = DS_TOPK as usize;
        let x = gpu_alloc(gpu, slot, m_us * dim_us * size_of::<f32>());
        let sho = gpu_alloc(gpu, slot, m_us * dim_us * size_of::<f32>());
        let mf = gpu_alloc(gpu, slot, m_us * 24 * size_of::<f32>());
        let h1 = gpu_alloc(gpu, slot, m_us * hc_us * dim_us * size_of::<u16>());
        let hs_ref = gpu_alloc(gpu, slot, m_us * hc_us * dim_us * size_of::<u16>());
        let hs_got = gpu_alloc(gpu, slot, m_us * hc_us * dim_us * size_of::<u16>());
        let mh_ref = gpu_alloc(gpu, slot, m_us * topk_us * inter_us * size_of::<f32>());
        let mh_got = gpu_alloc(gpu, slot, m_us * topk_us * inter_us * size_of::<f32>());
        let parts = gpu_alloc(gpu, slot, m_us * dim_us * 8 * size_of::<f32>());
        let etab_ref = gpu_alloc(gpu, slot, m_us * topk_us * size_of::<ExpertEntry>());
        let etab_grp = gpu_alloc(gpu, slot, 64 * size_of::<ExpertGroup>());
        let indirect = gpu_alloc(gpu, slot, 6 * size_of::<u32>());

        rng.fill_floats(
            core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), m_us * dim_us),
            0.25,
        );
        rng.fill_floats(
            core::slice::from_raw_parts_mut(sho.ptr.cast::<f32>(), m_us * dim_us),
            0.25,
        );
        rng.fill_floats(
            core::slice::from_raw_parts_mut(mf.ptr.cast::<f32>(), m_us * 24),
            0.25,
        );
        for slot_h in core::slice::from_raw_parts_mut(h1.ptr.cast::<u16>(), m_us * hc_us * dim_us) {
            *slot_h = bf16_trunc(rng.uniform() * 0.25);
        }

        let addrs = core::slice::from_raw_parts(
            addrs_fp4.ptr.cast::<LayerExpertAddr>(),
            DS_NUM_EXPERTS as usize,
        );
        {
            let dst_all =
                core::slice::from_raw_parts_mut(etab_ref.ptr.cast::<ExpertEntry>(), m_us * topk_us);
            for r in 0..m_us {
                let mut ids = [0i32; DS_TOPK as usize];
                let mut wts = [0.0_f32; DS_TOPK as usize];
                for k in 0..topk_us {
                    ids[k] = *rt.ptr.cast::<i32>().add(r * 16 + k);
                    wts[k] = *rt.ptr.cast::<f32>().add(r * 16 + 8 + k);
                }
                let sorted = sort_expert_entries(&ids, &wts, addrs);
                dst_all[r * topk_us..(r + 1) * topk_us].copy_from_slice(&sorted);
            }
        }

        ptr::write_bytes(hs_ref.ptr, 0, hs_ref.size);
        ptr::write_bytes(hs_got.ptr, 0, hs_got.size);
        ptr::write_bytes(parts.ptr, 0, parts.size);
        let mut cmd = gpu_begin(gpu);
        let topk = DS_TOPK;
        let pm: u32 = 0;
        for r in 0..m_us {
            gpu_select_kernel(&raw mut cmd, k_moe_up);
            gpu_bind_buffer(
                &raw mut cmd,
                0,
                &raw const etab_ref,
                r * topk_us * size_of::<ExpertEntry>(),
            );
            gpu_bind_buffer(&raw mut cmd, 1, &raw const x, r * dim_us * size_of::<f32>());
            gpu_bind_buffer(
                &raw mut cmd,
                2,
                &raw const mh_ref,
                r * topk_us * inter_us * size_of::<f32>(),
            );
            gpu_run_kernel(&raw mut cmd, DS_INTER / 32, DS_TOPK, 1, 256, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_moe_down);
            gpu_bind_buffer(
                &raw mut cmd,
                0,
                &raw const etab_ref,
                r * topk_us * size_of::<ExpertEntry>(),
            );
            gpu_bind_buffer(
                &raw mut cmd,
                1,
                &raw const mh_ref,
                r * topk_us * inter_us * size_of::<f32>(),
            );
            gpu_bind_buffer(
                &raw mut cmd,
                2,
                &raw const sho,
                r * dim_us * size_of::<f32>(),
            );
            gpu_bind_buffer(&raw mut cmd, 3, &raw const mf, r * 24 * size_of::<f32>());
            gpu_bind_buffer(
                &raw mut cmd,
                4,
                &raw const h1,
                r * hc_us * dim_us * size_of::<u16>(),
            );
            gpu_bind_buffer(
                &raw mut cmd,
                5,
                &raw const hs_ref,
                r * hc_us * dim_us * size_of::<u16>(),
            );
            gpu_copy_bytes(
                &raw mut cmd,
                6,
                (&raw const topk).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_copy_bytes(
                &raw mut cmd,
                7,
                (&raw const pm).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_bind_buffer(&raw mut cmd, 8, &raw const parts, 0);
            gpu_run_kernel(&raw mut cmd, DS_DIM / 4, 1, 1, 32 * DS_TOPK, 1, 1);
        }

        let rp = ResolveParams {
            m: M,
            topk: DS_TOPK,
            num_experts: DS_NUM_EXPERTS,
            up_x: DS_INTER / 32,
            down_x: DS_DIM / 32,
            copy_rt: 1,
            grp_div: 1,
        };
        gpu_select_kernel(&raw mut cmd, k_res_grp);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const rt, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const addrs_fp4, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const etab_grp, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const indirect, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const fast_rt, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            5,
            (&raw const rp).cast::<c_void>(),
            size_of::<ResolveParams>(),
        );
        gpu_run_kernel(&raw mut cmd, 1, 1, 1, 32, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_moe_up_g);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const etab_grp, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const x, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const mh_got, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            3,
            (&raw const topk).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel_indirect(&raw mut cmd, &raw const indirect, 0, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_moe_down_g);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const etab_grp, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const mh_got, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const parts, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            3,
            (&raw const topk).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel_indirect(
            &raw mut cmd,
            &raw const indirect,
            3 * size_of::<u32>(),
            256,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_parts_m);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const parts, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const sho, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const mf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const h1, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const hs_got, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            5,
            (&raw const topk).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(&raw mut cmd, DS_DIM / 256, M, 1, 256, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);

        assert!(
            bufs_equal(&hs_ref, &hs_got, hs_ref.size),
            "grouped MXFP4 projections must match single-row projections bit-for-bit"
        );
        assert!(
            bufs_equal(&rt, &fast_rt, m_us * 16 * size_of::<i32>()),
            "resolve_expert_groups copies the routing table"
        );

        let etab_one = gpu_alloc(gpu, slot, topk_us * size_of::<ExpertEntry>());
        let mut cmd = gpu_begin(gpu);
        let topk = DS_TOPK;
        gpu_select_kernel(&raw mut cmd, k_res_row);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const rt, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const addrs_fp4, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const etab_one, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const fast_rt, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const topk).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(&raw mut cmd, 1, 1, 1, 32, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);

        let mut ids0 = [0i32; DS_TOPK as usize];
        let mut wts0 = [0.0_f32; DS_TOPK as usize];
        for k in 0..topk_us {
            ids0[k] = *rt.ptr.cast::<i32>().add(k);
            wts0[k] = *rt.ptr.cast::<f32>().add(8 + k);
        }
        let fp4_addrs = core::slice::from_raw_parts(
            addrs_fp4.ptr.cast::<LayerExpertAddr>(),
            DS_NUM_EXPERTS as usize,
        );
        let want0 = sort_expert_entries(&ids0, &wts0, fp4_addrs);
        let got_bytes =
            core::slice::from_raw_parts(etab_one.ptr, size_of::<[ExpertEntry; DS_TOPK as usize]>());
        let want_bytes = core::slice::from_raw_parts(
            want0.as_ptr().cast::<u8>(),
            size_of::<[ExpertEntry; DS_TOPK as usize]>(),
        );
        assert_eq!(
            got_bytes, want_bytes,
            "resolve_experts_row matches host-sorted ExpertEntry table"
        );

        free_all(&mut fp4_ex);
        free_all(&mut [
            addrs_fp4, rt, fast_rt, x, sho, mf, h1, hs_ref, hs_got, mh_ref, mh_got, parts,
            etab_ref, etab_grp, indirect, etab_one,
        ]);
        gpu_commit_residency(gpu);
    }
}

/// Tests `kv_window_batch`, `attend_*_batch`, and `attn_out_batch` against single-row kernels.
unsafe fn check_ds_batched_attention(gpu: *mut Gpu, slot: *mut MemorySlot, rng: &mut Lcg) {
    /// Concurrent state count batched together.
    const M: u32 = 4;
    /// Compressed KV rows allocated for selection.
    const COMP_ROWS: u32 = 256;
    /// Maximum position in the cosine/sine table.
    const POS_MAX: u32 = 400;

    // SAFETY: All GPU buffers are freed and residency updated before returning.
    unsafe {
        let k_kv = gpu_find_kernel(gpu, c"kv_window".as_ptr());
        let k_kv_b = gpu_find_kernel(gpu, c"kv_window_batch".as_ptr());
        let k_sc = gpu_find_kernel(gpu, c"attend_scores".as_ptr());
        let k_vl = gpu_find_kernel(gpu, c"attend_values".as_ptr());
        let k_cb = gpu_find_kernel(gpu, c"attend_combine".as_ptr());
        let k_sc_b = gpu_find_kernel(gpu, c"attend_scores_batch".as_ptr());
        let k_vl_b = gpu_find_kernel(gpu, c"attend_values_batch".as_ptr());
        let k_cb_b = gpu_find_kernel(gpu, c"attend_combine_batch".as_ptr());
        let k_out = gpu_find_kernel(gpu, c"attn_out".as_ptr());
        let k_out_b = gpu_find_kernel(gpu, c"attn_out_batch".as_ptr());

        let m_us = M as usize;
        let hd_us = DS_HEAD_DIM as usize;
        let h_us = DS_HEADS as usize;
        let chunks = (DS_ATT_ROWS / DS_ATT_CHUNK) as usize;
        let kv = gpu_alloc(gpu, slot, m_us * hd_us * size_of::<f32>());
        let kv_norm = gpu_alloc(gpu, slot, hd_us * size_of::<f32>());
        let cs = gpu_alloc(gpu, slot, (POS_MAX as usize) * 32 * 2 * size_of::<f32>());
        let q = gpu_alloc(gpu, slot, m_us * h_us * hd_us * size_of::<f32>());
        let sink = gpu_alloc(gpu, slot, h_us * size_of::<f32>());
        let comp = gpu_alloc(gpu, slot, (COMP_ROWS as usize) * hd_us * size_of::<u16>());
        let sel = gpu_alloc(gpu, slot, m_us * 513 * size_of::<i32>());
        let mut ring_ref = [Buf::default(); M as usize];
        let mut ring_got = [Buf::default(); M as usize];
        let o_ref = gpu_alloc(gpu, slot, m_us * h_us * hd_us * size_of::<f32>());
        let o_got = gpu_alloc(gpu, slot, m_us * h_us * hd_us * size_of::<f32>());
        let sc = gpu_alloc(
            gpu,
            slot,
            m_us * h_us * (DS_ATT_ROWS as usize) * size_of::<f32>(),
        );
        let cmax = gpu_alloc(gpu, slot, m_us * chunks * h_us * size_of::<f32>());
        let part = gpu_alloc(gpu, slot, m_us * chunks * h_us * 514 * size_of::<f32>());
        let kwtgt = gpu_alloc(gpu, slot, m_us * size_of::<KvWinTarget>());
        let atgt = gpu_alloc(gpu, slot, m_us * size_of::<AttTarget>());

        gpu_set_resident(&raw const q, 1);
        gpu_set_resident(&raw const comp, 1);
        gpu_set_resident(&raw const sel, 1);
        gpu_set_resident(&raw const cs, 1);
        gpu_set_resident(&raw const o_got, 1);
        let ring_elems = (DS_RING as usize) * hd_us;
        for r in 0..m_us {
            ring_ref[r] = gpu_alloc(gpu, slot, ring_elems * size_of::<u16>());
            ring_got[r] = gpu_alloc(gpu, slot, ring_elems * size_of::<u16>());
            gpu_set_resident(&raw const ring_got[r], 1);
            let rr = core::slice::from_raw_parts_mut(ring_ref[r].ptr.cast::<u16>(), ring_elems);
            let rg = core::slice::from_raw_parts_mut(ring_got[r].ptr.cast::<u16>(), ring_elems);
            for (dst_r, dst_g) in rr.iter_mut().zip(rg.iter_mut()) {
                let v = bf16_trunc(rng.uniform() * 0.25);
                *dst_r = v;
                *dst_g = v;
            }
        }
        gpu_commit_residency(gpu);

        rng.fill_floats(
            core::slice::from_raw_parts_mut(kv.ptr.cast::<f32>(), m_us * hd_us),
            0.5,
        );
        rng.fill_floats(
            core::slice::from_raw_parts_mut(kv_norm.ptr.cast::<f32>(), hd_us),
            1.0,
        );
        rng.fill_floats(
            core::slice::from_raw_parts_mut(q.ptr.cast::<f32>(), m_us * h_us * hd_us),
            0.25,
        );
        rng.fill_floats(
            core::slice::from_raw_parts_mut(sink.ptr.cast::<f32>(), h_us),
            0.5,
        );
        for slot_c in
            core::slice::from_raw_parts_mut(comp.ptr.cast::<u16>(), (COMP_ROWS as usize) * hd_us)
        {
            *slot_c = bf16_trunc(rng.uniform() * 0.25);
        }
        {
            let cs_s =
                core::slice::from_raw_parts_mut(cs.ptr.cast::<f32>(), (POS_MAX as usize) * 32 * 2);
            for p in 0..(POS_MAX as usize) {
                for i in 0..32usize {
                    let angle = (p as f32) * (10_000.0_f32).powf(-(i as f32) / 32.0);
                    let base = (p * 32 + i) * 2;
                    cs_s[base] = angle.cos();
                    cs_s[base + 1] = angle.sin();
                }
            }
        }

        let pos: [u32; M as usize] = [15, 130, 220, 310];
        let sel_n: [u32; M as usize] = [0, 45, 128, 200];
        for r in 0..m_us {
            let sr = core::slice::from_raw_parts_mut(sel.ptr.cast::<i32>().add(r * 513), 513);
            sr[0] = sel_n[r] as i32;
            for (i, slot_sel) in sr[1..1 + (sel_n[r] as usize)].iter_mut().enumerate() {
                *slot_sel = (i % (COMP_ROWS as usize)) as i32;
            }
            *kwtgt.ptr.cast::<KvWinTarget>().add(r) = KvWinTarget {
                ring: ring_got[r].address,
                win: WinParams {
                    pos: pos[r],
                    base: 0,
                    modulus: DS_RING,
                },
                pad: 0,
            };
            let ar = AttParams {
                win: WinParams {
                    pos: pos[r],
                    base: 0,
                    modulus: DS_RING,
                },
                first: 0,
                comp_rows: u32::from(sel_n[r] > 0),
                packed: 0,
                slice_off: 0,
                page_shift: 0,
                pad: 0,
            };
            let qr = (r * h_us * hd_us * size_of::<f32>()) as u64;
            let so = (r * 513 * size_of::<i32>()) as u64;
            *atgt.ptr.cast::<AttTarget>().add(r) = AttTarget {
                q: q.address + qr,
                ring: ring_got[r].address,
                comp: comp.address,
                sel: sel.address + so,
                cs: cs.address,
                o: o_got.address + qr,
                at: ar,
            };
        }

        let mut cmd = gpu_begin(gpu);
        for r in 0..m_us {
            let wp = WinParams {
                pos: pos[r],
                base: 0,
                modulus: DS_RING,
            };
            gpu_select_kernel(&raw mut cmd, k_kv);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const kv, r * hd_us * size_of::<f32>());
            gpu_bind_buffer(&raw mut cmd, 1, &raw const kv_norm, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const cs, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const ring_ref[r], 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const wp).cast::<c_void>(),
                size_of::<WinParams>(),
            );
            gpu_run_kernel(&raw mut cmd, 1, 1, 1, 512, 1, 1);

            let ar = AttParams {
                win: wp,
                first: 0,
                comp_rows: u32::from(sel_n[r] > 0),
                packed: 0,
                slice_off: 0,
                page_shift: 0,
                pad: 0,
            };
            let qr = r * h_us * hd_us * size_of::<f32>();
            let so = r * 513 * size_of::<i32>();
            gpu_select_kernel(&raw mut cmd, k_sc);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const q, qr);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const ring_ref[r], 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const comp, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const sel, so);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const cs, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const sc, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const cmax, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                7,
                (&raw const ar).cast::<c_void>(),
                size_of::<AttParams>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                DS_HEADS / 4,
                DS_ATT_ROWS / (2 * DS_ATT_CHUNK),
                1,
                512,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_vl);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ring_ref[r], 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const comp, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const sel, so);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const sc, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const cmax, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const part, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                6,
                (&raw const ar).cast::<c_void>(),
                size_of::<AttParams>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                DS_HEADS / 8,
                DS_ATT_ROWS / (2 * DS_ATT_CHUNK),
                1,
                512,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_cb);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const part, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const cmax, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const sink, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const o_ref, qr);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const sel, so);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const ar).cast::<c_void>(),
                size_of::<AttParams>(),
            );
            gpu_run_kernel(&raw mut cmd, DS_HEADS, 2, 1, 128, 1, 1);

            let pos_r = pos[r];
            gpu_select_kernel(&raw mut cmd, k_out);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const o_ref, qr);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const cs, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const o_ref, qr);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const pos_r).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(&raw mut cmd, DS_HEADS * DS_HEAD_DIM / 256, 1, 1, 256, 1, 1);
        }

        gpu_select_kernel(&raw mut cmd, k_kv_b);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const kv, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const kv_norm, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const cs, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const kwtgt, 0);
        gpu_run_kernel(&raw mut cmd, M, 1, 1, 512, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_sc_b);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const atgt, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const sc, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const cmax, 0);
        gpu_run_kernel(
            &raw mut cmd,
            DS_HEADS / 4,
            DS_ATT_ROWS / (2 * DS_ATT_CHUNK),
            M,
            512,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_vl_b);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const atgt, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const sc, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const cmax, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const part, 0);
        gpu_run_kernel(
            &raw mut cmd,
            DS_HEADS / 8,
            DS_ATT_ROWS / (2 * DS_ATT_CHUNK),
            M,
            512,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_cb_b);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const atgt, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const part, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const cmax, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const sink, 0);
        gpu_run_kernel(&raw mut cmd, DS_HEADS, 2, M, 128, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_out_b);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const o_got, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const cs, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const o_got, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            3,
            (&raw const pos).cast::<c_void>(),
            size_of::<[u32; M as usize]>(),
        );
        gpu_run_kernel(&raw mut cmd, DS_HEADS * DS_HEAD_DIM / 256, M, 1, 256, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);

        let mut rings_eq = true;
        for r in 0..m_us {
            rings_eq &= bufs_equal(&ring_ref[r], &ring_got[r], ring_ref[r].size);
        }
        assert!(rings_eq, "kv_window_batch matches kv_window bit-for-bit");
        assert!(
            bufs_equal(&o_ref, &o_got, o_ref.size),
            "attend_*_batch and attn_out_batch match single-row kernels bit-for-bit"
        );

        free_all(&mut ring_ref);
        free_all(&mut ring_got);
        free_all(&mut [
            kv, kv_norm, cs, q, sink, comp, sel, o_ref, o_got, sc, cmax, part, kwtgt, atgt,
        ]);
        gpu_commit_residency(gpu);
    }
}

/// Tests `moe_up_m_q` and multi-group `x_bf16 + mm_fp8` for bit-for-bit parity.
unsafe fn check_ds_prefill_kernels(gpu: *mut Gpu, slot: *mut MemorySlot, rng: &mut Lcg) {
    /// Non-tile-aligned pair count exercising partial tile tails.
    const M: u32 = 29;
    /// Rows for the multi-group `mm_fp8` check.
    const GM: u32 = 140;
    /// Output columns per group for `mm_fp8`.
    const GN: u32 = 128;
    /// Inner dimension per group for `mm_fp8`.
    const GK: u32 = 512;
    /// Number of parallel groups in `x_bf16` and `mm_fp8`.
    const GROUPS: u32 = 4;

    // SAFETY: All GPU buffers are freed and residency updated before returning.
    unsafe {
        let k_up_m = gpu_find_kernel(gpu, c"moe_up_m".as_ptr());
        let k_quant = gpu_find_kernel(gpu, c"act_quant_mxfp4".as_ptr());
        let k_up_m_q = gpu_find_kernel(gpu, c"moe_up_m_q".as_ptr());
        let k_gather = gpu_find_kernel(gpu, c"gather_mxfp4".as_ptr());

        let w = gpu_alloc(gpu, slot, DS_FP4_W_BYTES + DS_FP4_S_BYTES);
        gpu_set_resident(&raw const w, 1);
        gpu_commit_residency(gpu);
        rng.fill_bytes(core::slice::from_raw_parts_mut(w.ptr, DS_FP4_W_BYTES));
        for byte in core::slice::from_raw_parts_mut(w.ptr.add(DS_FP4_W_BYTES), DS_FP4_S_BYTES) {
            *byte = (122 + rng.next_u32() % 5) as u8;
        }

        let tile = gpu_alloc(gpu, slot, size_of::<MoeTile>());
        *tile.ptr.cast::<MoeTile>() = MoeTile {
            p: [w.address, w.address + DS_FP4_W_BYTES as u64],
            reserved: 0,
            start: 0,
            count: M,
        };
        let m_us = M as usize;
        let dim_us = DS_DIM as usize;
        let inter_us = DS_INTER as usize;
        let x = gpu_alloc(gpu, slot, m_us * dim_us * size_of::<f32>());
        let ptok = gpu_alloc(gpu, slot, m_us * size_of::<i32>());
        let pw = gpu_alloc(gpu, slot, m_us * size_of::<f32>());
        let xh = gpu_alloc(gpu, slot, (m_us + 64) * dim_us * size_of::<u16>());
        let h_f32 = gpu_alloc(gpu, slot, m_us * inter_us * size_of::<f32>());
        let hh_ref = gpu_alloc(gpu, slot, (m_us + 64) * inter_us * size_of::<u16>());
        let hh_got = gpu_alloc(gpu, slot, (m_us + 64) * inter_us * size_of::<u16>());
        rng.fill_floats(
            core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), m_us * dim_us),
            0.25,
        );
        for r in 0..m_us {
            *ptok.ptr.cast::<i32>().add(r) = r as i32;
            *pw.ptr.cast::<f32>().add(r) = 0.2 + 0.03 * (r as f32);
        }
        ptr::write_bytes(xh.ptr, 0, xh.size);
        ptr::write_bytes(hh_ref.ptr, 0, hh_ref.size);
        ptr::write_bytes(hh_got.ptr, 0, hh_got.size);

        let np = M;
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, k_gather);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const x, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const ptok, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const xh, 0);
        gpu_run_kernel(&raw mut cmd, DS_DIM / 4 / 256, M, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_up_m);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const tile, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const xh, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pw, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const h_f32, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const np).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(&raw mut cmd, 1, DS_INTER / 64, 1, 128, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_quant);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const h_f32, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const hh_ref, 0);
        gpu_run_kernel(&raw mut cmd, M * DS_INTER / 256, 1, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_up_m_q);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const tile, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const xh, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pw, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const hh_got, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const np).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(&raw mut cmd, 1, DS_INTER / 64, 1, 128, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);

        assert!(
            bufs_equal(&hh_ref, &hh_got, m_us * inter_us * size_of::<u16>()),
            "moe_up_m_q matches moe_up_m + act_quant_mxfp4 bit-for-bit"
        );

        let m_pad = GM.div_ceil(128) * 128;
        let k_x_bf16 = gpu_find_kernel(gpu, c"x_bf16".as_ptr());
        let k_mm_fp8 = gpu_find_kernel(gpu, c"mm_fp8".as_ptr());
        let gw = gpu_alloc(gpu, slot, (GROUPS * GN * GK) as usize);
        let gs = gpu_alloc(gpu, slot, (GROUPS * (GN / 32) * (GK / 32)) as usize);
        let gx = gpu_alloc(gpu, slot, (GM * GROUPS * GK) as usize * size_of::<f32>());
        let gxb = gpu_alloc(gpu, slot, (GROUPS * m_pad * GK) as usize * size_of::<u16>());
        let gy_ref = gpu_alloc(gpu, slot, (GM * GROUPS * GN) as usize * size_of::<f32>());
        let gy_got = gpu_alloc(gpu, slot, (GM * GROUPS * GN) as usize * size_of::<f32>());
        rng.fill_bytes(core::slice::from_raw_parts_mut(gw.ptr, gw.size));
        for byte in core::slice::from_raw_parts_mut(gs.ptr, gs.size) {
            *byte = (122 + rng.next_u32() % 5) as u8;
        }
        rng.fill_floats(
            core::slice::from_raw_parts_mut(gx.ptr.cast::<f32>(), (GM * GROUPS * GK) as usize),
            0.25,
        );
        ptr::write_bytes(gy_ref.ptr, 0, gy_ref.size);
        ptr::write_bytes(gy_got.ptr, 0, gy_got.size);

        cmd = gpu_begin(gpu);
        let klm: [u32; 3] = [GK, GROUPS * GK, m_pad];
        let mp = MmParams {
            m: GM,
            n: GN,
            k: GK,
            round: 1,
            lda: GK,
            ldy: GROUPS * GN,
        };
        let tgrid = GN.div_ceil(64) * GM.div_ceil(128);
        for g in 0..GROUPS {
            gpu_select_kernel(&raw mut cmd, k_x_bf16);
            gpu_bind_buffer(
                &raw mut cmd,
                0,
                &raw const gx,
                (g * GK) as usize * size_of::<f32>(),
            );
            gpu_bind_buffer(&raw mut cmd, 1, &raw const gxb, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const klm).cast::<c_void>(),
                size_of::<[u32; 3]>(),
            );
            gpu_run_kernel(&raw mut cmd, GK / 256, GM, 1, 64, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_mm_fp8);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const gw, (g * GN * GK) as usize);
            gpu_bind_buffer(
                &raw mut cmd,
                1,
                &raw const gs,
                (g * (GN / 32) * (GK / 32)) as usize,
            );
            gpu_bind_buffer(&raw mut cmd, 2, &raw const gxb, 0);
            gpu_bind_buffer(
                &raw mut cmd,
                3,
                &raw const gy_ref,
                (g * GN) as usize * size_of::<f32>(),
            );
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const mp).cast::<c_void>(),
                size_of::<MmParams>(),
            );
            gpu_run_kernel(&raw mut cmd, tgrid, 1, 1, 128, 1, 1);
        }

        gpu_select_kernel(&raw mut cmd, k_x_bf16);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const gx, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const gxb, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const klm).cast::<c_void>(),
            size_of::<[u32; 3]>(),
        );
        gpu_run_kernel(&raw mut cmd, GK / 256, GM, GROUPS, 64, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_mm_fp8);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const gw, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const gs, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const gxb, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const gy_got, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const mp).cast::<c_void>(),
            size_of::<MmParams>(),
        );
        gpu_run_kernel(&raw mut cmd, tgrid, GROUPS, 1, 128, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);

        assert!(
            bufs_equal(&gy_ref, &gy_got, gy_ref.size),
            "multi-group x_bf16 + mm_fp8 matches single-group bit-for-bit"
        );

        free_all(&mut [
            w, tile, x, ptok, pw, xh, h_f32, hh_ref, hh_got, gw, gs, gx, gxb, gy_ref, gy_got,
        ]);
        gpu_commit_residency(gpu);
    }
}

/// Tests fused `mv_fp8_hc_post` and `mvm_fp8_hc_post` against separate projection and `hc_post`.
unsafe fn check_ds_mv_fp8_hc_post(gpu: *mut Gpu, slot: *mut MemorySlot, rng: &mut Lcg) {
    /// Input column count for the fused projection.
    const K: u32 = 1024;
    /// Mixing coefficient count per row.
    const MIX_N: u32 = 24;
    /// Maximum batch row count tested (`1..=2`).
    const MAX_R: u32 = 2;

    // SAFETY: All GPU buffers are freed before returning.
    unsafe {
        let k_mv = gpu_find_kernel(gpu, c"mv_fp8".as_ptr());
        let k_mvm = gpu_find_kernel(gpu, c"mvm_fp8".as_ptr());
        let k_post = gpu_find_kernel(gpu, c"hc_post".as_ptr());
        let k_mv_post = gpu_find_kernel(gpu, c"mv_fp8_hc_post".as_ptr());
        let k_mvm_post = gpu_find_kernel(gpu, c"mvm_fp8_hc_post".as_ptr());

        let w = gpu_alloc(gpu, slot, (DS_DIM * K) as usize);
        let s = gpu_alloc(gpu, slot, ((DS_DIM / 32) * (K / 32)) as usize);
        let x = gpu_alloc(gpu, slot, (MAX_R * K) as usize * size_of::<f32>());
        let ao = gpu_alloc(gpu, slot, (MAX_R * DS_DIM) as usize * size_of::<f32>());
        let mix = gpu_alloc(gpu, slot, (MAX_R * MIX_N) as usize * size_of::<f32>());
        let res = gpu_alloc(
            gpu,
            slot,
            (MAX_R * DS_HC * DS_DIM) as usize * size_of::<u16>(),
        );
        let out_ref = gpu_alloc(
            gpu,
            slot,
            (MAX_R * DS_HC * DS_DIM) as usize * size_of::<u16>(),
        );
        let out_got = gpu_alloc(
            gpu,
            slot,
            (MAX_R * DS_HC * DS_DIM) as usize * size_of::<u16>(),
        );

        rng.fill_bytes(core::slice::from_raw_parts_mut(w.ptr, w.size));
        for byte in core::slice::from_raw_parts_mut(s.ptr, s.size) {
            *byte = (122 + rng.next_u32() % 5) as u8;
        }
        rng.fill_floats(
            core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), (MAX_R * K) as usize),
            0.25,
        );
        rng.fill_floats(
            core::slice::from_raw_parts_mut(mix.ptr.cast::<f32>(), (MAX_R * MIX_N) as usize),
            0.5,
        );
        for slot_r in core::slice::from_raw_parts_mut(
            res.ptr.cast::<u16>(),
            (MAX_R * DS_HC * DS_DIM) as usize,
        ) {
            *slot_r = bf16_trunc(rng.uniform() * 0.25);
        }

        for split in [1u32, 8u32] {
            let tgs = (DS_DIM * split).div_ceil(32);
            for m in 1u32..=MAX_R {
                let mp = MvmParams {
                    mv: MvParams {
                        n: DS_DIM,
                        k: K,
                        group_rows: DS_DIM,
                        group_k: 0,
                        round: 1,
                        split,
                    },
                    m,
                    lda: K,
                    ldy: DS_DIM,
                };
                let out_bytes = (m * DS_HC * DS_DIM) as usize * size_of::<u16>();
                ptr::write_bytes(out_ref.ptr, 0, out_bytes);
                ptr::write_bytes(out_got.ptr, 0, out_bytes);

                let (param_ptr, param_len) = if m == 1 {
                    ((&raw const mp.mv).cast::<c_void>(), size_of::<MvParams>())
                } else {
                    ((&raw const mp).cast::<c_void>(), size_of::<MvmParams>())
                };

                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, if m == 1 { k_mv } else { k_mvm });
                gpu_bind_buffer(&raw mut cmd, 0, &raw const w, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const s, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const x, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ao, 0);
                gpu_copy_bytes(&raw mut cmd, 4, param_ptr, param_len);
                gpu_run_kernel(&raw mut cmd, tgs, 1, 1, 256, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_post);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const ao, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const mix, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const res, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const out_ref, 0);
                gpu_run_kernel(&raw mut cmd, DS_DIM / 256, m, 1, 256, 1, 1);

                gpu_select_kernel(&raw mut cmd, if m == 1 { k_mv_post } else { k_mvm_post });
                gpu_bind_buffer(&raw mut cmd, 0, &raw const w, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const s, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const x, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const mix, 0);
                gpu_copy_bytes(&raw mut cmd, 4, param_ptr, param_len);
                gpu_bind_buffer(&raw mut cmd, 5, &raw const res, 0);
                gpu_bind_buffer(&raw mut cmd, 6, &raw const out_got, 0);
                gpu_run_kernel(&raw mut cmd, tgs, 1, 1, 256, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);

                assert!(
                    bufs_equal(&out_ref, &out_got, out_bytes),
                    "fused mv_fp8_hc_post matches separate projection and hc_post (m={m}, split={split})"
                );
            }
        }

        free_all(&mut [w, s, x, ao, mix, res, out_ref, out_got]);
    }
}

/// Checks the unnormalized stream mixture and the previous token of each draft.
///
/// # Safety
/// The calling test owns the GPU and a live memory slot for its buffers.
unsafe fn check_ds_confidence(gpu: *mut Gpu, slot: *mut MemorySlot) {
    /// Width of a DSpark Markov embedding.
    const RANK: usize = 256;
    /// Number of mixture coefficients per hidden row.
    const MIX: usize = 24;
    /// Two rows use different tokens and a different stream in each mixture.
    const ROWS: usize = 2;
    // SAFETY: The buffers cover both rows, and the command finishes before any host read.
    unsafe {
        let dim = DS_DIM as usize;
        let mut h = gpu_alloc(gpu, slot, ROWS * DS_HC as usize * dim * size_of::<u16>());
        let mut mix = gpu_alloc(gpu, slot, ROWS * MIX * size_of::<f32>());
        let mut embed = gpu_alloc(gpu, slot, ROWS * RANK * size_of::<u16>());
        let mut weights = gpu_alloc(gpu, slot, (dim + RANK) * size_of::<f32>());
        let mut tokens = gpu_alloc(gpu, slot, ROWS * size_of::<i32>());
        let out = gpu_alloc(gpu, slot, ROWS * size_of::<f32>());
        h.zero_fill();
        mix.zero_fill();
        embed.zero_fill();
        weights.zero_fill();
        h.as_slice_mut::<u16>()[dim - 1] = ref_bf16(3.0);
        h.as_slice_mut::<u16>()[ROWS * DS_HC as usize * dim - 1] = ref_bf16(-2.0);
        mix.as_slice_mut::<f32>()[0] = 0.5;
        mix.as_slice_mut::<f32>()[MIX + DS_HC as usize - 1] = 1.0;
        embed.as_slice_mut::<u16>()[0] = ref_bf16(4.0);
        embed.as_slice_mut::<u16>()[RANK] = ref_bf16(1.0);
        tokens.as_slice_mut::<i32>()[..ROWS].copy_from_slice(&[1, 0]);
        weights.as_slice_mut::<f32>()[dim - 1] = 2.0;
        weights.as_slice_mut::<f32>()[dim] = -1.0;
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(
            &raw mut cmd,
            gpu_find_kernel(gpu, c"dspark_confidence".as_ptr()),
        );
        for (i, buf) in [&h, &mix, &embed, &tokens, &weights, &out]
            .into_iter()
            .enumerate()
        {
            gpu_bind_buffer(&raw mut cmd, i as c_int, buf, 0);
        }
        gpu_run_kernel(&raw mut cmd, ROWS as u32, 1, 1, RANK as u32, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);
        assert_eq!(&out.as_slice::<f32>()[..ROWS], &[2.0, -8.0]);
        free_all(&mut [h, mix, embed, tokens, weights, out]);
    }
}

/// Checks every pair of bytes against the original byte order, including signed zero.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_deepseek_packed_weights() {
    /// Each thread checks one possible 16-bit input and a different upper half.
    const PATTERNS: u32 = 1 << 16;
    /// Threads per group in the weight-decoding test.
    const THREADS: u32 = 256;
    /// Decode adjacent nibbles separately to check the paired implementation.
    const CHECK: &str = r#"
kernel void check_ds_weight_codes(device uint *failed [[buffer(0)]],
                                  uint i [[thread_position_in_grid]]) {
    uint w = i | ((i ^ 0xA55Au) << 16);
    float4 a, b;
    fp4x8_raw(w, a, b);
    uint bad = any(as_type<uint4>(ds_fp8_pairs(w)) != as_type<uint4>(fp8x4(w))) ? 1u : 0u;
    for (uint j = 0; j < 4; ++j) {
        uint byte = (w >> (8 * j)) & 255u;
        float2 expected = float2(e2m1x2((byte & 15u) | ((byte >> 4) << 16)));
        float2 actual = j < 2 ? float2(a[2 * j], a[2 * j + 1])
                              : float2(b[2 * (j - 2)], b[2 * (j - 2) + 1]);
        if (any(as_type<uint2>(actual) != as_type<uint2>(expected))) bad |= 2u;
    }
    failed[i] = bad;
}
"#;
    // SAFETY: One output word per thread. Wait before reading and reclaiming the buffer.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_library(Some(CHECK));
        let mut failed = gpu_alloc(gpu, slot, PATTERNS as usize * size_of::<u32>());
        let kernel = gpu_find_kernel(gpu, c"check_ds_weight_codes".as_ptr());
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, kernel);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const failed, 0);
        gpu_run_kernel(&raw mut cmd, PATTERNS / THREADS, 1, 1, THREADS, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);
        let mismatch = failed.as_slice::<u32>()[..PATTERNS as usize]
            .iter()
            .position(|&v| v != 0);
        gpu_free(&raw mut failed);
        memory_free(memory);
        assert_eq!(mismatch, None);
    }
}

/// Tests DeepSeek multi-row matrix-vector products, grouped MXFP4 experts, batched attention, prefill kernels, and fused `hc_post`.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_deepseek_decode() {
    // SAFETY: Each sub-check frees all of its GPU buffers before `memory_free`.
    unsafe {
        let memory = memory_new();
        let slot = memory_shared(memory);
        let gpu = compile_library(None);
        let mut rng = Lcg::new(0x1357_9bdf);

        check_ds_mvm(gpu, slot, &mut rng);
        check_ds_grouped_experts(gpu, slot, &mut rng);
        check_ds_batched_attention(gpu, slot, &mut rng);
        check_ds_prefill_kernels(gpu, slot, &mut rng);
        check_ds_mv_fp8_hc_post(gpu, slot, &mut rng);
        check_ds_confidence(gpu, slot);
        memory_free(memory);
    }
}
