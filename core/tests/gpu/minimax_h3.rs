//! Metal GPU integration tests for MiniMax-H3 quantization, LoRA, Qwen3-VL text,
//! and Qwen3-VL vision encoder kernels.

use core::ffi::{CStr, c_int, c_void};
use core::ptr;
use eremite_core::gpu::{
    Buf, Gpu, gpu_alloc, gpu_find_kernel, gpu_free, gpu_new, gpu_return_freed_memory,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{
    MemoryAccount, MemorySlot, memory_account_init, memory_free, memory_new, memory_shared,
};

/// Owned Metal GPU buffer freed automatically on drop.
struct OwnedBuf {
    /// Underlying Metal buffer descriptor.
    raw: Buf,
}

impl OwnedBuf {
    /// Allocates `bytes` on `gpu` billed to `slot`.
    fn alloc(gpu: *mut Gpu, slot: *mut MemorySlot, bytes: usize) -> Self {
        // SAFETY: `gpu` and `slot` remain live until after every `OwnedBuf` drops.
        let raw = unsafe { gpu_alloc(gpu, slot, bytes) };
        Self { raw }
    }

    /// Returns a pointer to the underlying Metal buffer descriptor.
    fn as_ptr(&self) -> *const Buf {
        &raw const self.raw
    }

    /// Returns the total byte capacity of this buffer.
    fn size(&self) -> usize {
        self.raw.size
    }

    /// Fills every byte of the mapped allocation with `value`.
    fn fill_bytes(&mut self, value: u8) {
        // SAFETY: Exclusive borrow of mapped unified-memory allocation.
        unsafe { ptr::write_bytes(self.raw.ptr, value, self.raw.size) };
    }

    /// Returns a shared typed slice of `len` elements at byte offset 0.
    fn as_slice<T>(&self, len: usize) -> &[T] {
        assert!(len * core::mem::size_of::<T>() <= self.raw.size);
        // SAFETY: Unified Metal buffer is page-aligned and sized for `len` items of `T`.
        unsafe { core::slice::from_raw_parts(self.raw.ptr.cast::<T>(), len) }
    }

    /// Returns a mutable typed slice of `len` elements at byte offset 0.
    fn as_mut_slice<T>(&mut self, len: usize) -> &mut [T] {
        assert!(len * core::mem::size_of::<T>() <= self.raw.size);
        // SAFETY: Exclusive borrow of page-aligned unified memory sized for `len` items of `T`.
        unsafe { core::slice::from_raw_parts_mut(self.raw.ptr.cast::<T>(), len) }
    }
}

impl Drop for OwnedBuf {
    /// Releases the Metal GPU buffer once while its `MemorySlot` is live.
    fn drop(&mut self) {
        if self.raw.is_valid() {
            // SAFETY: Releases the allocation once while its owning `MemorySlot` is live.
            unsafe { gpu_free(&raw mut self.raw) };
        }
    }
}

/// Compiles the embedded Metal library and returns a fresh GPU handle.
fn open_gpu() -> *mut Gpu {
    // SAFETY: `kernel_library_source` returns the static embedded shader source and byte length.
    unsafe {
        let mut source_bytes = 0usize;
        let source = kernel_library_source(&raw mut source_bytes);
        gpu_new(source, source_bytes)
    }
}

/// Resolves a compiled Metal kernel by NUL-terminated name.
fn find_kernel(gpu: *mut Gpu, name: &CStr) -> c_int {
    // SAFETY: `gpu` is live and `name` is NUL-terminated.
    unsafe { gpu_find_kernel(gpu, name.as_ptr()) }
}

/// Records and prints a single check outcome.
fn record_check(failures: &mut usize, ok: bool, what: &str) {
    println!("{}: {what}", if ok { "ok" } else { "FAIL" });
    if !ok {
        *failures += 1;
    }
}

/// Advances a 32-bit xorshift PRNG state and returns the next word.
fn rng_next(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Returns a uniform float in `[-1, 1)` from a 32-bit xorshift state.
fn rng_float(state: &mut u32) -> f32 {
    (rng_next(state) & 0x00FF_FFFF) as f32 / 0x0080_0000_u32 as f32 - 1.0
}

/// Encodes `v` as a raw 16-bit BF16 code using round-to-nearest ties-to-even.
fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    let rounding = 0x7FFF_u32 + ((u >> 16) & 1);
    (u.wrapping_add(rounding) >> 16) as u16
}

/// Decodes a raw 16-bit BF16 code to FP32.
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Rounds `v` to the nearest BF16 value returned as FP32.
fn to_bf16_f32(v: f32) -> f32 {
    let u = v.to_bits();
    let rounding = 0x7FFF_u32 + ((u >> 16) & 1);
    f32::from_bits(u.wrapping_add(rounding) & 0xFFFF_0000)
}

/// Binds a typed `#[repr(C)]` parameter value inline at argument slot `idx`.
fn copy_param<T>(cmd: *mut eremite_core::gpu::GpuCommandBuffer, idx: c_int, param: &T) {
    // SAFETY: Caller passes an active command buffer and initialized `param`.
    unsafe {
        eremite_core::gpu::gpu_copy_bytes(
            cmd,
            idx,
            ptr::from_ref(param).cast::<c_void>(),
            core::mem::size_of_val(param),
        );
    }
}

/// Quantization kernel checks ported from `tests/gpu/minimax_h3_quant.c`.
mod quant_test {
    use super::{
        OwnedBuf, bf16_to_f32, copy_param, f32_to_bf16, find_kernel, record_check, rng_float,
        rng_next, to_bf16_f32,
    };
    use core::ffi::c_int;
    use eremite_core::engine::safetensors::{tensor_index_close, tensor_index_open_file};
    use eremite_core::engine::weights::{weight_group_free, weight_group_load, weight_group_new};
    use eremite_core::gpu::{
        Buf, Gpu, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_run_kernel, gpu_select_kernel,
        gpu_sync,
    };
    use eremite_core::memory::{MemoryAccount, MemorySlot};
    use eremite_core::model::minimax_h3::quant::{
        MINIMAX_H3_CONVROT_GROUP, MINIMAX_H3_SCALE_TILE_COLS, MINIMAX_H3_SCALE_TILE_ROWS,
        get_tensor, minimax_h3_nvfp4_scales_add, minimax_h3_read_scalar_f32,
        minimax_h3_unswizzle_nvfp4_scales,
    };
    use std::ffi::CString;
    use std::fs;
    use std::time::Instant;

    /// Tile height used to pad activation matrices for 128-row matmul tiles.
    const TILE_M: usize = 128;
    /// Tile width of one matmul threadgroup along output columns.
    const TILE_N: usize = 64;
    /// Threads per threadgroup for matmul kernels.
    const MM_THREADS: u32 = 128;
    /// Threads per threadgroup for ConvRot and RMSNorm kernels.
    const CONVROT_THREADS: u32 = 256;
    /// Minimum per-row activation scale matching row-wise INT8 quantization.
    const INT8_SCALE_MIN: f32 = 1e-30;
    /// Largest positive magnitude used to scale INT8 activations.
    const INT8_MAX_VAL: f32 = 127.0;
    /// Relative tolerance for NVFP4 BF16 matmul comparison against FP32 CPU sum.
    const NVFP4_REL_TOL: f32 = 1e-2;
    /// Absolute tolerance floor for NVFP4 BF16 matmul comparison.
    const NVFP4_ABS_TOL: f32 = 1e-3;
    /// Absolute tolerance for INT8-ConvRot matmul comparison against CPU reference.
    const INT8_ABS_TOL: f32 = 1e-3;
    /// Lookup table mapping 3-bit FP4 E2M1 magnitudes to FP32 values.
    const FP4_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    /// Base 4x4 regular Hadamard matrix for ConvRot Kronecker expansion.
    const H4: [[f32; 4]; 4] = [
        [1.0, 1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
    ];

    /// Parameters passed to `minimax_h3_x_bf16`.
    #[repr(C)]
    #[allow(dead_code)]
    struct Bf16XParam {
        /// Active row count.
        m: u32,
        /// Inner column count.
        k: u32,
        /// Input row stride in elements.
        lda: u32,
        /// Non-zero when `pre_quant_scale` is applied.
        has_scale: u32,
    }

    /// Parameters passed to `minimax_h3_mm_nvfp4`.
    #[repr(C)]
    #[allow(dead_code)]
    struct Nvfp4MMParam {
        /// Active row count.
        m: u32,
        /// Output column count.
        n: u32,
        /// Inner column count.
        k: u32,
        /// Output row stride in elements.
        ldy: u32,
        /// Per-tensor NVFP4 global scale.
        scale2: f32,
    }

    /// Parameters passed to `minimax_h3_convrot_quant_i8`.
    #[repr(C)]
    #[allow(dead_code)]
    struct ConvRotParam {
        /// Active row count.
        m: u32,
        /// Inner column count.
        k: u32,
        /// Input row stride in elements.
        lda: u32,
    }

    /// Parameters passed to `minimax_h3_swiglu_convrot`.
    #[repr(C)]
    #[allow(dead_code)]
    struct SwigluConvRotParam {
        /// Active row count.
        m: u32,
        /// Half-width inner dimension.
        k: u32,
    }

    /// Parameters passed to `minimax_h3_swiglu_chunked`.
    #[repr(C)]
    #[allow(dead_code)]
    struct SwigluChunkedParam {
        /// Active row count.
        rows: u32,
        /// Half-width inner dimension.
        inner: u32,
    }

    /// Parameters passed to `minimax_h3_rmsnorm`.
    #[repr(C)]
    #[allow(dead_code)]
    struct RmsNormParam {
        /// Row width in floats.
        n: u32,
        /// Normalization epsilon.
        eps: f32,
    }

    /// Parameters passed to `minimax_h3_rmsnorm_convrot`.
    #[repr(C)]
    #[allow(dead_code)]
    struct RmsNormConvRotParam {
        /// Active row count.
        m: u32,
        /// Row width in floats.
        k: u32,
        /// Normalization epsilon.
        eps: f32,
    }

    /// Parameters passed to `minimax_h3_mm_int8`.
    #[repr(C)]
    #[allow(dead_code)]
    struct Int8MMParam {
        /// Active row count.
        m: u32,
        /// Output column count.
        n: u32,
        /// Inner column count.
        k: u32,
        /// Output row stride in elements.
        ldy: u32,
        /// Non-zero when bias is added.
        has_bias: u32,
    }

    /// Decodes an FP4 E2M1 nibble to FP32.
    fn decode_fp4(nib: u8) -> f32 {
        let v = FP4_LUT[(nib & 7) as usize];
        if (nib & 8) != 0 { -v } else { v }
    }

    /// Decodes a non-NaN FP8 E4M3 byte to FP32.
    fn decode_fp8_e4m3(b: u8) -> f32 {
        let exp = (b >> 3) & 15;
        let mant = b & 7;
        let v = if exp != 0 {
            (1.0 + f32::from(mant) * 0.125) * 2.0_f32.powi(i32::from(exp) - 7)
        } else {
            f32::from(mant) * 2.0_f32.powi(-9)
        };
        if (b & 128) != 0 { -v } else { v }
    }

    /// Swizzles a row-major `rows x cols` byte matrix into cuBLASLt's 128x4 blocked layout.
    fn to_blocked_ref(plain: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        let tr = MINIMAX_H3_SCALE_TILE_ROWS as usize;
        let tc = MINIMAX_H3_SCALE_TILE_COLS as usize;
        let rb_count = rows.div_ceil(tr);
        let cb_count = cols.div_ceil(tc);
        let mut blocked = vec![0u8; rb_count * cb_count * tr * tc];
        for r in 0..rows {
            let rb = r / tr;
            let r_in = r % tr;
            let sub = r_in / 32;
            let lane = r_in % 32;
            for c in 0..cols {
                let cb = c / tc;
                let c_in = c % tc;
                let idx = (rb * cb_count + cb) * 512 + lane * 16 + sub * 4 + c_in;
                blocked[idx] = plain[r * cols + c];
            }
        }
        blocked
    }

    /// Builds the explicit 256x256 ConvRot regular Hadamard matrix `H_4^{\otimes 4} / 16`.
    fn build_hadamard256() -> Vec<f32> {
        let g = MINIMAX_H3_CONVROT_GROUP as usize;
        let mut h = vec![0.0_f32; g * g];
        for r in 0..g {
            let (r0, r1, r2, r3) = ((r >> 6) & 3, (r >> 4) & 3, (r >> 2) & 3, r & 3);
            for c in 0..g {
                let (c0, c1, c2, c3) = ((c >> 6) & 3, (c >> 4) & 3, (c >> 2) & 3, c & 3);
                h[r * g + c] = H4[r0][c0] * H4[r1][c1] * H4[r2][c2] * H4[r3][c3] * (1.0 / 16.0);
            }
        }
        h
    }

    /// Tests cuBLASLt NVFP4 scale unswizzling and `WeightGroup` loading from disk.
    fn test_scale_unswizzle(gpu: *mut Gpu, account: *mut MemoryAccount, failures: &mut usize) {
        let shapes = [(131usize, 6usize), (5120, 320)];
        let mut exact = true;
        for (rows, cols) in shapes {
            let plain_bytes = rows * cols;
            let plain: Vec<u8> = (0..plain_bytes)
                .map(|i| ((i * 37 + 11) & 0x7E) as u8)
                .collect();
            let mut roundtrip = vec![0u8; plain_bytes];
            let blocked = to_blocked_ref(&plain, rows, cols);
            // SAFETY: `roundtrip` holds `rows * cols` bytes and `blocked` is full tiled size.
            unsafe {
                minimax_h3_unswizzle_nvfp4_scales(
                    roundtrip.as_mut_ptr(),
                    blocked.as_ptr(),
                    rows as c_int,
                    cols as c_int,
                );
            }
            exact &= plain == roundtrip;
        }
        record_check(
            failures,
            exact,
            "cuBLASLt blocked NVFP4 scales unswizzle byte for byte",
        );

        let dir =
            std::env::temp_dir().join(format!("eremite-minimax-h3-quant-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("test.safetensors");
        let rows = 128usize;
        let cols = 8usize;
        let plain_bytes = rows * cols;
        let plain: Vec<u8> = (0..plain_bytes)
            .map(|i| ((i * 19 + 5) & 0x7E) as u8)
            .collect();
        let blocked = to_blocked_ref(&plain, rows, cols);
        let blocked_bytes = blocked.len();
        let scalar_val: f32 = 0.03125;
        let header = format!(
            "{{\"scales\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{rows},{cols}],\
             \"data_offsets\":[0,{blocked_bytes}]}},\
             \"scale2\":{{\"dtype\":\"F32\",\"shape\":[],\
             \"data_offsets\":[{blocked_bytes},{}]}}}}",
            blocked_bytes + 4
        );
        let hlen = header.len() as u64;
        let mut file_bytes = Vec::with_capacity(8 + header.len() + blocked_bytes + 4);
        file_bytes.extend_from_slice(&hlen.to_le_bytes());
        file_bytes.extend_from_slice(header.as_bytes());
        file_bytes.extend_from_slice(&blocked);
        file_bytes.extend_from_slice(&scalar_val.to_le_bytes());
        fs::write(&path, &file_bytes).expect("write temp safetensors");

        let c_path = CString::new(path.to_string_lossy().as_bytes()).expect("cstr path");
        let mut scale_buf = Buf::default();
        // SAFETY: Opens the temporary safetensors file, loads scales into `scale_buf`, and closes both.
        let load_ok = unsafe {
            let idx = tensor_index_open_file(c_path.as_ptr());
            let read_s2 = minimax_h3_read_scalar_f32(get_tensor(idx, "scale2"));
            let group = weight_group_new(gpu, account, c"nvfp4-scales-test".as_ptr());
            minimax_h3_nvfp4_scales_add(
                group,
                &raw mut scale_buf,
                get_tensor(idx, "scales"),
                rows as c_int,
                cols as c_int,
            );
            let loaded = weight_group_load(group);
            let got_slice = if loaded != 0 {
                core::slice::from_raw_parts(scale_buf.ptr, plain_bytes)
            } else {
                &[]
            };
            let ok = loaded != 0
                && read_s2.to_bits() == scalar_val.to_bits()
                && got_slice == plain.as_slice();
            weight_group_free(group);
            tensor_index_close(idx);
            ok
        };
        record_check(
            failures,
            load_ok,
            "WeightGroup loads and unswizzles NVFP4 scales from a file",
        );
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    /// Tests the NVFP4 linear kernel with and without `pre_quant_scale` across multiple `M`.
    fn test_nvfp4_linear(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_x_bf16 = find_kernel(gpu, c"minimax_h3_x_bf16");
        let k_mm = find_kernel(gpu, c"minimax_h3_mm_nvfp4");
        let k_narrow = find_kernel(gpu, c"minimax_h3_mm_nvfp4_narrow");
        let ms = [
            1usize,
            17,
            65,
            131,
            16,
            32,
            33,
            TILE_M / 2,
            TILE_M,
            TILE_M + 32,
            2 * TILE_M,
        ];
        let k = 256usize;
        let n = 192usize;
        let mut rng = 0x1234_5678_u32;

        let mut w_buf = OwnedBuf::alloc(gpu, slot, n * (k / 2));
        let mut s_buf = OwnedBuf::alloc(gpu, slot, n * (k / 16));
        let mut pre_buf = OwnedBuf::alloc(gpu, slot, k * 2);
        let w_len = w_buf.size();
        for b in w_buf.as_mut_slice::<u8>(w_len) {
            *b = (rng_next(&mut rng) & 0xFF) as u8;
        }
        let s_len = s_buf.size();
        for b in s_buf.as_mut_slice::<u8>(s_len) {
            let mag = (rng_next(&mut rng) % 0x68) as u8;
            let sign = ((rng_next(&mut rng) & 1) << 7) as u8;
            *b = sign | mag;
        }
        for p in pre_buf.as_mut_slice::<u16>(k) {
            *p = f32_to_bf16(0.5 + 0.5 * rng_float(&mut rng));
        }
        let scale2 = 0.015625_f32;

        let w_s = w_buf.as_slice::<u8>(n * (k / 2));
        let s_s = s_buf.as_slice::<u8>(n * (k / 16));
        let pre_bf16 = pre_buf.as_slice::<u16>(k);
        let mut ok_plain = true;
        let mut ok_pre = true;

        for m in ms {
            let padded_m = m.div_ceil(TILE_M) * TILE_M;
            let mut x_buf = OwnedBuf::alloc(gpu, slot, m * k * 4);
            let xb_buf = OwnedBuf::alloc(gpu, slot, padded_m * k * 2);
            let y_buf = OwnedBuf::alloc(gpu, slot, m * n * 4);
            for v in x_buf.as_mut_slice::<f32>(m * k) {
                *v = rng_float(&mut rng);
            }
            let x_f32 = x_buf.as_slice::<f32>(m * k);

            for use_pre in [false, true] {
                let xp = Bf16XParam {
                    m: m as u32,
                    k: k as u32,
                    lda: k as u32,
                    has_scale: u32::from(use_pre),
                };
                let mp = Nvfp4MMParam {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    ldy: n as u32,
                    scale2,
                };
                let project = |cmd: *mut eremite_core::gpu::GpuCommandBuffer,
                               kernel,
                               dst: &OwnedBuf,
                               tile_m,
                               tile_n| {
                    // SAFETY: Both outputs cover the live rows. The packed input includes its padding.
                    unsafe {
                        gpu_select_kernel(cmd, kernel);
                        gpu_bind_buffer(cmd, 0, w_buf.as_ptr(), 0);
                        gpu_bind_buffer(cmd, 1, s_buf.as_ptr(), 0);
                        gpu_bind_buffer(cmd, 2, xb_buf.as_ptr(), 0);
                        gpu_bind_buffer(cmd, 3, dst.as_ptr(), 0);
                        copy_param(cmd, 4, &mp);
                        gpu_run_kernel(
                            cmd,
                            n.div_ceil(tile_n) as u32,
                            m.div_ceil(tile_m) as u32,
                            1,
                            MM_THREADS,
                            1,
                            1,
                        );
                    }
                };
                // SAFETY: Bound buffers cover all dispatched tiles and stay live through `gpu_sync`.
                unsafe {
                    let mut cmd = gpu_begin(gpu);
                    gpu_select_kernel(&raw mut cmd, k_x_bf16);
                    gpu_bind_buffer(&raw mut cmd, 0, x_buf.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 1, pre_buf.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 2, xb_buf.as_ptr(), 0);
                    copy_param(&raw mut cmd, 3, &xp);
                    gpu_run_kernel(
                        &raw mut cmd,
                        ((k / 4) as u32).div_ceil(32),
                        padded_m as u32,
                        1,
                        32,
                        1,
                        1,
                    );

                    project(&raw mut cmd, k_mm, &y_buf, TILE_M, TILE_N);
                    gpu_commit(&raw mut cmd);
                    gpu_sync(gpu);
                }

                // Compare both pipelines on the same live rows, including a short tail.
                {
                    let narrow = OwnedBuf::alloc(gpu, slot, padded_m * n * size_of::<f32>());
                    // SAFETY: The activation buffer stays live until the command completes.
                    unsafe {
                        let mut cmd = gpu_begin(gpu);
                        project(&raw mut cmd, k_narrow, &narrow, TILE_M / 2, TILE_N / 2);
                        gpu_commit(&raw mut cmd);
                        gpu_sync(gpu);
                    }
                    assert!(
                        y_buf.as_slice::<u32>(m * n) == narrow.as_slice::<u32>(m * n),
                        "narrow projection with {m} rows, scaled = {use_pre}"
                    );
                }

                let y_got = y_buf.as_slice::<f32>(m * n);
                for r in 0..m {
                    for c in 0..n {
                        let mut sum = 0.0_f32;
                        let wr = &w_s[c * (k / 2)..(c + 1) * (k / 2)];
                        let sr = &s_s[c * (k / 16)..(c + 1) * (k / 16)];
                        for j in 0..k {
                            let mut xv = x_f32[r * k + j];
                            if use_pre {
                                xv *= bf16_to_f32(pre_bf16[j]);
                            }
                            xv = to_bf16_f32(xv);
                            let byte = wr[j / 2];
                            let nib = if (j & 1) != 0 { byte & 0xF } else { byte >> 4 };
                            let wv = to_bf16_f32(decode_fp4(nib) * decode_fp8_e4m3(sr[j / 16]));
                            sum += xv * wv;
                        }
                        let ref_val = sum * scale2;
                        let got = y_got[r * n + c];
                        let diff = (got - ref_val).abs();
                        let tol = NVFP4_ABS_TOL.max(ref_val.abs() * NVFP4_REL_TOL);
                        if !got.is_finite() || diff > tol {
                            if use_pre {
                                ok_pre = false;
                            } else {
                                ok_plain = false;
                            }
                        }
                    }
                }
            }
        }
        record_check(
            failures,
            ok_plain,
            "NVFP4 linear matches the CPU hi-nibble-first reference",
        );
        record_check(
            failures,
            ok_pre,
            "NVFP4 linear with pre_quant_scale matches the CPU reference",
        );
    }

    /// Compares a fused projection with materializing it before the residual update.
    fn check_residual(
        gpu: *mut Gpu,
        slot: *mut MemorySlot,
        failures: &mut usize,
        params: &Int8MMParam,
        inputs: [&OwnedBuf; 5],
        projected: &OwnedBuf,
    ) {
        let (m, n) = (params.m as usize, params.n as usize);
        let gated = params.has_bias == 0;
        let (add, product) = if gated {
            (c"minimax_h3_dit_gate_add", c"minimax_h3_mm_int8_gated")
        } else {
            (c"minimax_h3_add_scaled", c"minimax_h3_mm_int8_scaled")
        };
        let mut rng = 42;
        let mut scale = OwnedBuf::alloc(gpu, slot, 4 * n * size_of::<f32>());
        let mut ids = OwnedBuf::alloc(gpu, slot, m * size_of::<u32>());
        // Select the second half of one of two modulation rows.
        let gate = [2 * params.n, params.n];
        for x in scale.as_mut_slice::<f32>(4 * n) {
            *x = rng_float(&mut rng);
        }
        for (i, x) in ids.as_mut_slice::<u32>(m).iter_mut().enumerate() {
            *x = (i % 2) as u32;
        }
        let bytes = m * n * size_of::<f32>();
        let mut expected = OwnedBuf::alloc(gpu, slot, bytes);
        let mut actual = OwnedBuf::alloc(gpu, slot, bytes);
        for v in expected.as_mut_slice::<f32>(m * n) {
            *v = rng_float(&mut rng);
        }
        actual
            .as_mut_slice::<f32>(m * n)
            .copy_from_slice(expected.as_slice(m * n));
        // SAFETY: Rows, scales, and both outputs remain valid until both passes complete.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            let cmd = &raw mut cmd;
            gpu_select_kernel(cmd, find_kernel(gpu, add));
            gpu_bind_buffer(cmd, 0, expected.as_ptr(), 0);
            gpu_bind_buffer(cmd, 1, projected.as_ptr(), 0);
            gpu_bind_buffer(cmd, 2, scale.as_ptr(), 0);
            if gated {
                gpu_bind_buffer(cmd, 3, ids.as_ptr(), 0);
                copy_param(cmd, 4, &[params.m, params.n, gate[0], gate[1]]);
            } else {
                copy_param(cmd, 3, &[params.m, params.n]);
            }
            gpu_run_kernel(
                cmd,
                params.n.div_ceil(MM_THREADS),
                params.m,
                1,
                MM_THREADS,
                1,
                1,
            );
            gpu_select_kernel(cmd, find_kernel(gpu, product));
            for (i, buffer) in inputs[..4].iter().enumerate() {
                gpu_bind_buffer(cmd, i as i32, buffer.as_ptr(), 0);
            }
            if gated {
                gpu_bind_buffer(cmd, 4, scale.as_ptr(), 0);
                gpu_bind_buffer(cmd, 7, ids.as_ptr(), 0);
                copy_param(cmd, 8, &gate);
            } else {
                gpu_bind_buffer(cmd, 4, inputs[4].as_ptr(), 0);
                gpu_bind_buffer(cmd, 7, scale.as_ptr(), 0);
            }
            gpu_bind_buffer(cmd, 5, actual.as_ptr(), 0);
            copy_param(cmd, 6, params);
            let tiles = (m.div_ceil(TILE_M) * n.div_ceil(TILE_N)) as u32;
            gpu_run_kernel(cmd, tiles, 1, 1, MM_THREADS, 1, 1);
            gpu_commit(cmd);
            gpu_sync(gpu);
        }
        record_check(
            failures,
            actual.as_slice::<u8>(bytes) == expected.as_slice::<u8>(bytes),
            if gated {
                "row-gated INT8 projection matches two dispatches"
            } else {
                "channel-scaled INT8 projection matches two dispatches"
            },
        );
    }

    /// Tests ConvRot block-256 Hadamard rotation, row-wise INT8 quantization, and INT8 matmul.
    fn test_convrot_int8(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_rot = find_kernel(gpu, c"minimax_h3_convrot_quant_i8");
        let k_mm = find_kernel(gpu, c"minimax_h3_mm_int8");
        let group_size = MINIMAX_H3_CONVROT_GROUP as usize;
        let h256 = build_hadamard256();

        let ms = [1usize, 16, 17, 33, TILE_M, 131];
        let k = 512usize;
        let n = 192usize;
        let mut rng = 0x8765_4321_u32;

        let mut w_buf = OwnedBuf::alloc(gpu, slot, n * k);
        let mut ws_buf = OwnedBuf::alloc(gpu, slot, n * 4);
        let mut bias_buf = OwnedBuf::alloc(gpu, slot, n * 4);
        for wv in w_buf.as_mut_slice::<i8>(n * k) {
            *wv = ((rng_next(&mut rng) % 255) as i32 - 127) as i8;
        }
        for c in 0..n {
            ws_buf.as_mut_slice::<f32>(n)[c] = 0.002 + 0.004 * rng_float(&mut rng).abs();
            bias_buf.as_mut_slice::<f32>(n)[c] = rng_float(&mut rng) * 0.5;
        }
        let w_i8 = w_buf.as_slice::<i8>(n * k);
        let ws_f32 = ws_buf.as_slice::<f32>(n);
        let bias_f32 = bias_buf.as_slice::<f32>(n);

        let mut quant_ok = true;
        let mut mm_no_bias_ok = true;
        let mut mm_bias_ok = true;
        let mut rot_ref = vec![0.0_f32; k];
        let mut q_ref = vec![0_i8; k];

        for m in ms {
            let padded_m = m.div_ceil(TILE_M) * TILE_M;
            let mut x_buf = OwnedBuf::alloc(gpu, slot, m * k * 4);
            let xq_buf = OwnedBuf::alloc(gpu, slot, padded_m * k);
            let xs_buf = OwnedBuf::alloc(gpu, slot, m * 4);
            let y_buf = OwnedBuf::alloc(gpu, slot, m * n * 4);
            for r in 0..m {
                // Keep the last row of multi-row batches all zeros to check the scale floor.
                let all_zero = m > 1 && r == m - 1;
                let row = &mut x_buf.as_mut_slice::<f32>(m * k)[r * k..(r + 1) * k];
                for v in row {
                    *v = if all_zero {
                        0.0
                    } else {
                        rng_float(&mut rng) * 3.0
                    };
                }
            }
            let x_f32 = x_buf.as_slice::<f32>(m * k);

            let rp = ConvRotParam {
                m: m as u32,
                k: k as u32,
                lda: k as u32,
            };
            // SAFETY: Bound buffers cover `padded_m` rows and remain live past `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_rot);
                gpu_bind_buffer(&raw mut cmd, 0, x_buf.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, xq_buf.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, xs_buf.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &rp);
                gpu_run_kernel(&raw mut cmd, padded_m as u32, 1, 1, CONVROT_THREADS, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            let xq_got = xq_buf.as_slice::<i8>(padded_m * k);
            let xs_got = xs_buf.as_slice::<f32>(m);
            if xq_got[m * k..padded_m * k].iter().any(|&v| v != 0) {
                quant_ok = false;
            }

            for r in 0..m {
                let xr = &x_f32[r * k..(r + 1) * k];
                let mut amax = 0.0_f32;
                for g in 0..(k / group_size) {
                    let xg = &xr[g * group_size..(g + 1) * group_size];
                    let rg = &mut rot_ref[g * group_size..(g + 1) * group_size];
                    for (c, out_c) in rg.iter_mut().enumerate() {
                        let mut sum = 0.0_f32;
                        for (i, &xv) in xg.iter().enumerate() {
                            sum += xv * h256[i * group_size + c];
                        }
                        *out_c = sum;
                        amax = amax.max(sum.abs());
                    }
                }
                let s_ref = (amax / INT8_MAX_VAL).max(INT8_SCALE_MIN);
                if (xs_got[r] - s_ref).abs() > 1e-7_f32.max(s_ref * 1e-5) {
                    quant_ok = false;
                }
                for j in 0..k {
                    let scaled = rot_ref[j] / s_ref;
                    let rounded = scaled.round_ties_even().clamp(-128.0, 127.0);
                    q_ref[j] = rounded as i32 as i8;
                    let diff = (i32::from(xq_got[r * k + j]) - i32::from(q_ref[j])).abs();
                    if diff > 1
                        || (diff == 1 && ((scaled - scaled.floor()).abs() - 0.5).abs() > 1e-3)
                    {
                        quant_ok = false;
                    }
                }
            }

            for has_bias in [false, true] {
                let mp = Int8MMParam {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    ldy: n as u32,
                    has_bias: u32::from(has_bias),
                };
                // SAFETY: Bound buffers cover dispatched INT8 tiles and live past `gpu_sync`.
                unsafe {
                    let mut cmd = gpu_begin(gpu);
                    gpu_select_kernel(&raw mut cmd, k_mm);
                    gpu_bind_buffer(&raw mut cmd, 0, w_buf.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 1, ws_buf.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 2, xq_buf.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 3, xs_buf.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 4, bias_buf.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 5, y_buf.as_ptr(), 0);
                    copy_param(&raw mut cmd, 6, &mp);
                    gpu_run_kernel(
                        &raw mut cmd,
                        (n.div_ceil(TILE_N) * m.div_ceil(TILE_M)) as u32,
                        1,
                        1,
                        MM_THREADS,
                        1,
                        1,
                    );
                    gpu_commit(&raw mut cmd);
                    gpu_sync(gpu);
                }

                check_residual(
                    gpu,
                    slot,
                    failures,
                    &mp,
                    [&w_buf, &ws_buf, &xq_buf, &xs_buf, &bias_buf],
                    &y_buf,
                );
                let y_got = y_buf.as_slice::<f32>(m * n);
                for r in 0..m {
                    let xr = &xq_got[r * k..(r + 1) * k];
                    for c in 0..n {
                        let wr = &w_i8[c * k..(c + 1) * k];
                        let mut acc = 0_i32;
                        for (&xv, &wv) in xr.iter().zip(wr.iter()) {
                            acc += i32::from(xv) * i32::from(wv);
                        }
                        let bias_v = if has_bias { bias_f32[c] } else { 0.0 };
                        let ref_val = acc as f32 * (xs_got[r] * ws_f32[c]) + bias_v;
                        let got = y_got[r * n + c];
                        if !got.is_finite() || (got - ref_val).abs() > INT8_ABS_TOL {
                            if has_bias {
                                mm_bias_ok = false;
                            } else {
                                mm_no_bias_ok = false;
                            }
                        }
                    }
                }
            }
        }
        record_check(
            failures,
            quant_ok,
            "ConvRot block-256 Hadamard and per-row INT8 quantization match CPU",
        );
        record_check(
            failures,
            mm_no_bias_ok,
            "native INT8 matmul without bias matches CPU int32 sum",
        );
        record_check(
            failures,
            mm_bias_ok,
            "native INT8 matmul with bias matches CPU int32 sum",
        );
    }

    /// Tests INT8 row-scaled embedding lookup, preserving negative token IDs untouched.
    fn test_embed_int8(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_embed = find_kernel(gpu, c"minimax_h3_embed_int8");
        let vocab = 16usize;
        let dim = 64usize;
        let rows = 5usize;
        let mut table = OwnedBuf::alloc(gpu, slot, vocab * dim);
        let mut scale = OwnedBuf::alloc(gpu, slot, vocab * 4);
        let mut ids = OwnedBuf::alloc(gpu, slot, rows * 4);
        let mut out = OwnedBuf::alloc(gpu, slot, rows * dim * 4);
        for v in 0..vocab {
            scale.as_mut_slice::<f32>(vocab)[v] = 0.01 * (v + 1) as f32;
            let row = &mut table.as_mut_slice::<i8>(vocab * dim)[v * dim..(v + 1) * dim];
            for (d, cell) in row.iter_mut().enumerate() {
                *cell = (((v * 7 + d * 3) % 255) as i32 - 127) as i8;
            }
        }
        let token_ids: [c_int; 5] = [3, -1, 0, 15, -2];
        ids.as_mut_slice::<c_int>(rows).copy_from_slice(&token_ids);
        let sentinel = 42.5_f32;
        out.as_mut_slice::<f32>(rows * dim).fill(sentinel);
        let dim_u32 = dim as u32;

        // SAFETY: Bound buffers cover `vocab * dim` and `rows * dim` through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_embed);
            gpu_bind_buffer(&raw mut cmd, 0, table.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, scale.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, ids.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, out.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &dim_u32);
            gpu_run_kernel(&raw mut cmd, 1, rows as u32, 1, dim_u32, 1, 1);
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let t = table.as_slice::<i8>(vocab * dim);
        let s = scale.as_slice::<f32>(vocab);
        let out_f = out.as_slice::<f32>(rows * dim);
        let mut ok = true;
        for (r, &tid) in token_ids.iter().enumerate() {
            for d in 0..dim {
                let got = out_f[r * dim + d];
                let ref_val = if tid < 0 {
                    sentinel
                } else {
                    let uid = tid as usize;
                    f32::from(t[uid * dim + d]) * s[uid]
                };
                if (got - ref_val).abs() > 1e-6 {
                    ok = false;
                }
            }
        }
        record_check(
            failures,
            ok,
            "INT8 row-scaled embedding lookup matches CPU and keeps negative IDs",
        );
    }

    /// Tests single-pass and 2-pass fused SwiGLU and RMSNorm ConvRot kernels against unfused chains.
    fn test_fused_convrot(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_rot = find_kernel(gpu, c"minimax_h3_convrot_quant_i8");
        let k_sw = find_kernel(gpu, c"minimax_h3_swiglu_chunked");
        let k_sw_rot = find_kernel(gpu, c"minimax_h3_swiglu_convrot");
        let k_rms = find_kernel(gpu, c"minimax_h3_rmsnorm");
        let k_rms_rot = find_kernel(gpu, c"minimax_h3_rmsnorm_convrot");

        let k_pair = find_kernel(gpu, c"minimax_h3_adapter_input");
        let k_bf16 = find_kernel(gpu, c"minimax_h3_x_bf16");
        // Include each full-block input width and the two-pass fallback.
        let ks = [512usize, 16_640, 5376, 7168, 14336];
        let m = 5usize;
        let padded_m = m.div_ceil(TILE_M) * TILE_M;
        let mut rng = 0x5152_5354_u32;
        let mut sw_ok = true;
        let mut adapter_ok = true;
        let mut rms_ok = true;

        for k in ks {
            let mut in2 = OwnedBuf::alloc(gpu, slot, m * (2 * k) * 4);
            let mid = OwnedBuf::alloc(gpu, slot, m * k * 4);
            let mut w = OwnedBuf::alloc(gpu, slot, k * 4);
            let mut xq_ref = OwnedBuf::alloc(gpu, slot, padded_m * k);
            let xs_ref = OwnedBuf::alloc(gpu, slot, m * 4);
            let mut xq_got = OwnedBuf::alloc(gpu, slot, padded_m * k);
            let mut xs_got = OwnedBuf::alloc(gpu, slot, m * 4);

            for v in in2.as_mut_slice::<f32>(m * 2 * k) {
                *v = rng_float(&mut rng) * 2.0;
            }
            for v in w.as_mut_slice::<f32>(k) {
                *v = 0.5 + rng_float(&mut rng);
            }
            xq_ref.fill_bytes(0x5A);
            xq_got.fill_bytes(0x5A);

            let swp = SwigluChunkedParam {
                rows: m as u32,
                inner: k as u32,
            };
            let rp = ConvRotParam {
                m: m as u32,
                k: k as u32,
                lda: k as u32,
            };
            let swrp = SwigluConvRotParam {
                m: m as u32,
                k: k as u32,
            };
            // SAFETY: Bound buffers cover both unfused and fused SwiGLU+ConvRot dispatches.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_sw);
                gpu_bind_buffer(&raw mut cmd, 0, in2.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, mid.as_ptr(), 0);
                copy_param(&raw mut cmd, 2, &swp);
                gpu_run_kernel(&raw mut cmd, (k as u32).div_ceil(32), m as u32, 1, 32, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_rot);
                gpu_bind_buffer(&raw mut cmd, 0, mid.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, xq_ref.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, xs_ref.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &rp);
                gpu_run_kernel(&raw mut cmd, padded_m as u32, 1, 1, CONVROT_THREADS, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_sw_rot);
                gpu_bind_buffer(&raw mut cmd, 0, in2.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, xq_got.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, xs_got.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &swrp);
                gpu_run_kernel(&raw mut cmd, padded_m as u32, 1, 1, CONVROT_THREADS, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            if xq_ref.as_slice::<u8>(padded_m * k) != xq_got.as_slice::<u8>(padded_m * k)
                || xs_ref.as_slice::<u8>(m * 4) != xs_got.as_slice::<u8>(m * 4)
            {
                sw_ok = false;
            }

            // Compare the combined path to the two independent dispatches.
            // BF16 padding ends one tile earlier than INT8 for this row count.
            // One BF16 matrix tile spans 64 rows.
            const BF16_ROWS: usize = 64;
            // Poison every destination so stale results cannot satisfy the check.
            const SENTINEL: u8 = 0x5a;
            let padded_b = m.next_multiple_of(BF16_ROWS);
            let live_bytes = padded_b * k * size_of::<u16>();
            let xb_ref = OwnedBuf::alloc(gpu, slot, live_bytes);
            let mut xb = OwnedBuf::alloc(gpu, slot, padded_m * k * size_of::<u16>());
            let xp = Bf16XParam {
                m: rp.m,
                k: rp.k,
                lda: rp.lda,
                has_scale: 0,
            };
            // SAFETY: The conversion reads only the active rows in mid and writes
            // all padded BF16 rows. The scale input is unused when has_scale is zero.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_bf16);
                gpu_bind_buffer(&raw mut cmd, 0, mid.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, xb_ref.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &xp);
                gpu_run_kernel(
                    &raw mut cmd,
                    (rp.k / 4).div_ceil(32),
                    padded_b as u32,
                    1,
                    32,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }
            for (input, swiglu) in [(&mid, false), (&in2, true)] {
                let params = [rp.m, rp.k, padded_b as u32, u32::from(swiglu)];
                xb.fill_bytes(SENTINEL);
                xq_got.fill_bytes(SENTINEL);
                xs_got.fill_bytes(SENTINEL);
                // SAFETY: The input has one or two k-wide groups per row.
                // The output buffers cover their respective padded row counts.
                unsafe {
                    let mut cmd = gpu_begin(gpu);
                    gpu_select_kernel(&raw mut cmd, k_pair);
                    gpu_bind_buffer(&raw mut cmd, 0, input.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 1, xq_got.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 2, xs_got.as_ptr(), 0);
                    gpu_bind_buffer(&raw mut cmd, 3, xb.as_ptr(), 0);
                    copy_param(&raw mut cmd, 4, &params);
                    gpu_run_kernel(&raw mut cmd, padded_m as u32, 1, 1, CONVROT_THREADS, 1, 1);
                    gpu_commit(&raw mut cmd);
                    gpu_sync(gpu);
                }
                adapter_ok &= xq_ref.as_slice::<u8>(padded_m * k)
                    == xq_got.as_slice::<u8>(padded_m * k)
                    && xs_ref.as_slice::<u8>(m * 4) == xs_got.as_slice::<u8>(m * 4)
                    && xb_ref.as_slice::<u8>(live_bytes) == xb.as_slice::<u8>(live_bytes)
                    && xb.as_slice::<u8>(xb.size())[live_bytes..]
                        .iter()
                        .all(|&v| v == SENTINEL);
            }
            xq_ref.fill_bytes(0x5A);
            xq_got.fill_bytes(0x5A);
            let eps = 1e-5_f32;
            let rnp = RmsNormParam { n: k as u32, eps };
            let rnrp = RmsNormConvRotParam {
                m: m as u32,
                k: k as u32,
                eps,
            };
            // SAFETY: Bound buffers cover both unfused and fused RMSNorm+ConvRot dispatches.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_rms);
                gpu_bind_buffer(&raw mut cmd, 0, in2.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, mid.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &rnp);
                gpu_run_kernel(&raw mut cmd, m as u32, 1, 1, CONVROT_THREADS, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_rot);
                gpu_bind_buffer(&raw mut cmd, 0, mid.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, xq_ref.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, xs_ref.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &rp);
                gpu_run_kernel(&raw mut cmd, padded_m as u32, 1, 1, CONVROT_THREADS, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_rms_rot);
                gpu_bind_buffer(&raw mut cmd, 0, in2.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, xq_got.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, xs_got.as_ptr(), 0);
                copy_param(&raw mut cmd, 4, &rnrp);
                gpu_run_kernel(&raw mut cmd, padded_m as u32, 1, 1, CONVROT_THREADS, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }

            let qr = xq_ref.as_slice::<i8>(padded_m * k);
            let qg = xq_got.as_slice::<i8>(padded_m * k);
            let sr = xs_ref.as_slice::<f32>(m);
            let sg = xs_got.as_slice::<f32>(m);
            for r in 0..m {
                if (sr[r] - sg[r]).abs() > 1e-7_f32.max(sr[r] * 1e-5) {
                    rms_ok = false;
                }
                for (&rv, &gv) in qr[r * k..(r + 1) * k]
                    .iter()
                    .zip(qg[r * k..(r + 1) * k].iter())
                {
                    if (i32::from(rv) - i32::from(gv)).abs() > 1 {
                        rms_ok = false;
                    }
                }
            }
            if qg[m * k..padded_m * k].iter().any(|&v| v != 0) {
                rms_ok = false;
            }
        }
        record_check(
            failures,
            adapter_ok,
            "adapter input preserves BF16 rows, INT8 codes and scales, and both padding limits",
        );
        record_check(
            failures,
            sw_ok,
            "minimax_h3_swiglu_convrot matches unfused SwiGLU + ConvRot bit-for-bit across 1-pass and 2-pass widths",
        );
        record_check(
            failures,
            rms_ok,
            "minimax_h3_rmsnorm_convrot matches unfused RMSNorm + ConvRot across 1-pass and 2-pass widths",
        );
    }

    /// Times one DiT-sized INT8-ConvRot linear layer (`1024 x 5376 x 5376`).
    fn bench_realistic_shapes(gpu: *mut Gpu, slot: *mut MemorySlot) {
        let k_rot = find_kernel(gpu, c"minimax_h3_convrot_quant_i8");
        let k_mm_i8 = find_kernel(gpu, c"minimax_h3_mm_int8");
        let m = 1024usize;
        let k = 5376usize;
        let n = 5376usize;
        let mut w = OwnedBuf::alloc(gpu, slot, n * k);
        let mut ws = OwnedBuf::alloc(gpu, slot, n * 4);
        let mut bias = OwnedBuf::alloc(gpu, slot, n * 4);
        let mut x = OwnedBuf::alloc(gpu, slot, m * k * 4);
        let xq = OwnedBuf::alloc(gpu, slot, m * k);
        let xs = OwnedBuf::alloc(gpu, slot, m * 4);
        let y = OwnedBuf::alloc(gpu, slot, m * n * 4);
        w.fill_bytes(1);
        ws.fill_bytes(0);
        bias.fill_bytes(0);
        x.fill_bytes(0);
        let rp = ConvRotParam {
            m: m as u32,
            k: k as u32,
            lda: k as u32,
        };
        let mp = Int8MMParam {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            ldy: n as u32,
            has_bias: 0,
        };

        for iter in 0..5 {
            let t0 = Instant::now();
            // SAFETY: Buffers cover `m x k` and `n x k` and remain live through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_rot);
                gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, xq.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, xs.as_ptr(), 0);
                copy_param(&raw mut cmd, 3, &rp);
                gpu_run_kernel(&raw mut cmd, m as u32, 1, 1, CONVROT_THREADS, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }
            let t1 = Instant::now();
            // SAFETY: Buffers cover `m x n x k` tiles and remain live through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, k_mm_i8);
                gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, ws.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, xq.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, xs.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, bias.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 5, y.as_ptr(), 0);
                copy_param(&raw mut cmd, 6, &mp);
                gpu_run_kernel(
                    &raw mut cmd,
                    ((n / TILE_N) * (m / TILE_M)) as u32,
                    1,
                    1,
                    MM_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(gpu);
            }
            let t2 = Instant::now();
            if iter == 4 {
                println!(
                    "INT8-ConvRot {m}x{n}x{k}: rot {:.2} ms, mm {:.2} ms",
                    (t1 - t0).as_secs_f64() * 1000.0,
                    (t2 - t1).as_secs_f64() * 1000.0,
                );
            }
        }
    }

    /// Runs every MiniMax-H3 quantization GPU check and returns the failure count.
    pub(super) fn run(gpu: *mut Gpu, account: *mut MemoryAccount, slot: *mut MemorySlot) -> usize {
        let mut failures = 0usize;
        test_scale_unswizzle(gpu, account, &mut failures);
        test_nvfp4_linear(gpu, slot, &mut failures);
        test_convrot_int8(gpu, slot, &mut failures);
        test_fused_convrot(gpu, slot, &mut failures);
        test_embed_int8(gpu, slot, &mut failures);
        bench_realistic_shapes(gpu, slot);
        failures
    }
}

/// LoRA adapter kernel and safetensors loader checks ported from `tests/gpu/minimax_h3_lora.c`.
mod lora_test {
    use super::{OwnedBuf, bf16_to_f32, copy_param, f32_to_bf16, find_kernel, record_check};
    use core::ffi::c_int;
    use eremite_core::gpu::{
        Gpu, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_run_kernel, gpu_select_kernel, gpu_sync,
    };
    use eremite_core::memory::{MemoryAccount, MemorySlot};
    use eremite_core::model::minimax_h3::lora::{
        minimax_h3_lora_apply, minimax_h3_lora_close, minimax_h3_lora_dit_block,
        minimax_h3_lora_load, minimax_h3_lora_max_rank, minimax_h3_lora_open,
        minimax_h3_lora_refiner_block, minimax_h3_lora_required_bytes,
        minimax_h3_lora_workspace_bytes,
    };
    use eremite_core::model::minimax_h3::quant::MINIMAX_H3_VEC4_WIDTH;
    use std::ffi::CString;
    use std::fs;
    use std::path::Path;

    /// Row tile height for BF16 LoRA matrix kernels.
    const TILE_M: usize = 64;
    /// Column tile width for BF16 LoRA matrix kernels.
    const TILE_N: usize = 64;
    /// Threads per threadgroup for BF16 matrix kernels.
    const MM_THREADS: u32 = 128;
    /// Threads per threadgroup for BF16 activation packing.
    const GRID2D_THREADS: u32 = 32;
    /// Memory budget for the LoRA test account (512 MiB).
    pub(super) const TEST_BUDGET_BYTES: u64 = 512 << 20;
    /// Output projection row width matching MiniMax-H3 DiT and TokenRefiner.
    const OUT_N: usize = 5376;
    /// Output projection inner width matching MiniMax-H3 DiT and TokenRefiner.
    const OUT_K: usize = 7168;

    /// Parameters passed to `minimax_h3_x_bf16`.
    #[repr(C)]
    #[allow(dead_code)]
    struct TestBf16XParam {
        /// Active row count.
        m: u32,
        /// Inner width.
        k: u32,
        /// Input row stride.
        lda: u32,
        /// Scale flag (`0` when unscaled).
        has_scale: u32,
    }

    /// Parameters passed to `minimax_h3_mm_bf16_out_bf16`.
    #[repr(C)]
    #[allow(dead_code)]
    struct TestBf16MMParam {
        /// Active row count.
        m: u32,
        /// Output width.
        n: u32,
        /// Inner width.
        k: u32,
        /// Output row stride.
        ldy: u32,
        /// Bias flag (`0` when absent).
        has_bias: u32,
    }

    /// Parameters passed to `minimax_h3_mm_bf16_add`.
    #[repr(C)]
    #[allow(dead_code)]
    struct TestBf16MMAddParam {
        /// Active row count.
        m: u32,
        /// Output width.
        n: u32,
        /// Inner width.
        k: u32,
        /// Output row stride.
        ldy: u32,
        /// Runtime multiplier applied before accumulating into `y`.
        scale: f32,
    }

    /// Shape and scale descriptor for one direct LoRA kernel test.
    struct KernelCase {
        /// Active rows.
        m: usize,
        /// Output columns.
        n: usize,
        /// Inner input columns.
        k: usize,
        /// LoRA rank.
        r: usize,
        /// Runtime scale factor.
        scale: f32,
        /// Human-readable assertion label.
        label: &'static str,
    }

    /// Computes a deterministic signed pseudo-random float in `[-amp, amp]`.
    fn det_val(i: u64, amp: f32) -> f32 {
        let mut x = i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        let u = (x >> 11) as f64 * (1.0 / (1_u64 << 53) as f64);
        ((2.0 * u - 1.0) * f64::from(amp)) as f32
    }

    /// Verifies `minimax_h3_mm_bf16_out_bf16` + `minimax_h3_mm_bf16_add` against CPU BF16 reference.
    fn test_kernels(gpu: *mut Gpu, slot: *mut MemorySlot, case: &KernelCase, failures: &mut usize) {
        let k_x = find_kernel(gpu, c"minimax_h3_x_bf16");
        let k_out = find_kernel(gpu, c"minimax_h3_mm_bf16_out_bf16");
        let k_add = find_kernel(gpu, c"minimax_h3_mm_bf16_add");
        let (m, n, k, r) = (case.m, case.n, case.k, case.r);
        let padded = m.div_ceil(TILE_M) * TILE_M;

        let mut x = OwnedBuf::alloc(gpu, slot, m * k * core::mem::size_of::<f32>());
        let xb = OwnedBuf::alloc(gpu, slot, padded * k * core::mem::size_of::<u16>());
        let mut a = OwnedBuf::alloc(gpu, slot, r * k * core::mem::size_of::<u16>());
        let mut b = OwnedBuf::alloc(gpu, slot, n * r * core::mem::size_of::<u16>());
        let mut mid = OwnedBuf::alloc(gpu, slot, padded * r * core::mem::size_of::<u16>());
        let mut y = OwnedBuf::alloc(gpu, slot, m * n * core::mem::size_of::<f32>());

        for (i, v) in x.as_mut_slice::<f32>(m * k).iter_mut().enumerate() {
            *v = det_val(i as u64, 0.5);
        }
        for (i, v) in a.as_mut_slice::<u16>(r * k).iter_mut().enumerate() {
            *v = f32_to_bf16(det_val(i as u64 + 100_000, 0.1));
        }
        for (i, v) in b.as_mut_slice::<u16>(n * r).iter_mut().enumerate() {
            *v = f32_to_bf16(det_val(i as u64 + 200_000, 0.1));
        }
        let mut y0 = vec![0.0_f32; m * n];
        for (i, (y0v, yv)) in y0
            .iter_mut()
            .zip(y.as_mut_slice::<f32>(m * n).iter_mut())
            .enumerate()
        {
            let val = det_val(i as u64 + 300_000, 1.0);
            *y0v = val;
            *yv = val;
        }
        mid.fill_bytes(0x5A);

        let px = TestBf16XParam {
            m: m as u32,
            k: k as u32,
            lda: k as u32,
            has_scale: 0,
        };
        let pa = TestBf16MMParam {
            m: m as u32,
            n: r as u32,
            k: k as u32,
            ldy: r as u32,
            has_bias: 0,
        };
        let pb = TestBf16MMAddParam {
            m: m as u32,
            n: n as u32,
            k: r as u32,
            ldy: n as u32,
            scale: case.scale,
        };
        // SAFETY: All bound buffers cover padded tiles and remain live through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_x);
            gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, a.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, xb.as_ptr(), 0);
            copy_param(&raw mut cmd, 3, &px);
            gpu_run_kernel(
                &raw mut cmd,
                (k as u32 / MINIMAX_H3_VEC4_WIDTH).div_ceil(GRID2D_THREADS),
                padded as u32,
                1,
                GRID2D_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_out);
            gpu_bind_buffer(&raw mut cmd, 0, a.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, xb.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, mid.as_ptr(), 0);
            copy_param(&raw mut cmd, 3, &pa);
            gpu_run_kernel(
                &raw mut cmd,
                r.div_ceil(TILE_N) as u32,
                (padded / TILE_M) as u32,
                1,
                MM_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_add);
            gpu_bind_buffer(&raw mut cmd, 0, b.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, mid.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, y.as_ptr(), 0);
            copy_param(&raw mut cmd, 3, &pb);
            gpu_run_kernel(
                &raw mut cmd,
                n.div_ceil(TILE_N) as u32,
                (padded / TILE_M) as u32,
                1,
                MM_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let mp = mid.as_slice::<u16>(padded * r);
        let pad_zero = mp[m * r..padded * r].iter().all(|&v| v == 0);
        record_check(
            failures,
            pad_zero,
            "minimax_h3_mm_bf16_out_bf16 zeros padded rows past m",
        );

        let xp = x.as_slice::<f32>(m * k);
        let ap = a.as_slice::<u16>(r * k);
        let bp = b.as_slice::<u16>(n * r);
        let yp = y.as_slice::<f32>(m * n);
        let mut max_err = 0.0_f32;
        let mut mid_ref = vec![0_u16; r];
        for row in 0..m {
            let xr = &xp[row * k..(row + 1) * k];
            for (j, mr) in mid_ref.iter_mut().enumerate() {
                let aj = &ap[j * k..(j + 1) * k];
                let mut acc = 0.0_f32;
                for (&xv, &av) in xr.iter().zip(aj.iter()) {
                    acc += bf16_to_f32(f32_to_bf16(xv)) * bf16_to_f32(av);
                }
                *mr = f32_to_bf16(acc);
            }
            for col in 0..n {
                let bc = &bp[col * r..(col + 1) * r];
                let mut acc = 0.0_f32;
                for (&mv, &bv) in mid_ref.iter().zip(bc.iter()) {
                    acc += bf16_to_f32(mv) * bf16_to_f32(bv);
                }
                let ref_val = y0[row * n + col] + case.scale * acc;
                let err = (yp[row * n + col] - ref_val).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        if max_err >= 5e-3 {
            eprintln!("  {} max_err={max_err:.6}", case.label);
        }
        record_check(failures, max_err < 5e-3, case.label);
    }

    /// Writes a two-target ComfyUI safetensors LoRA file to `path`.
    fn write_test_lora(
        path: &Path,
        a0: &[u16],
        b0: &[u16],
        alpha0: f32,
        a1: &[u16],
        b1: &[u16],
        alpha1: f32,
    ) {
        let s_a0 = 128 * OUT_K * core::mem::size_of::<u16>();
        let s_b0 = OUT_N * 128 * core::mem::size_of::<u16>();
        let s_al = core::mem::size_of::<f32>();
        let s_a1 = 32 * OUT_K * core::mem::size_of::<u16>();
        let s_b1 = OUT_N * 32 * core::mem::size_of::<u16>();

        let off0 = 0;
        let off1 = off0 + s_al;
        let off2 = off1 + s_a0;
        let off3 = off2 + s_b0;
        let off4 = off3 + s_al;
        let off5 = off4 + s_a1;
        let off6 = off5 + s_b1;

        let hdr = format!(
            "{{\
             \"diffusion_model.blocks.0.attn.out_proj.alpha\":\
             {{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[{off0},{off1}]}},\
             \"diffusion_model.blocks.0.attn.out_proj.lora_A.weight\":\
             {{\"dtype\":\"BF16\",\"shape\":[128,{OUT_K}],\"data_offsets\":[{off1},{off2}]}},\
             \"diffusion_model.blocks.0.attn.out_proj.lora_B.weight\":\
             {{\"dtype\":\"BF16\",\"shape\":[{OUT_N},128],\"data_offsets\":[{off2},{off3}]}},\
             \"diffusion_model.token_refiner.blocks.0.attn.out_proj.alpha\":\
             {{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[{off3},{off4}]}},\
             \"diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_A.weight\":\
             {{\"dtype\":\"BF16\",\"shape\":[32,{OUT_K}],\"data_offsets\":[{off4},{off5}]}},\
             \"diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_B.weight\":\
             {{\"dtype\":\"BF16\",\"shape\":[{OUT_N},32],\"data_offsets\":[{off5},{off6}]}}\
             }}"
        );
        let mut out = Vec::with_capacity(8 + hdr.len() + off6);
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&alpha0.to_le_bytes());
        for &w in a0 {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in b0 {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&alpha1.to_le_bytes());
        for &w in a1 {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in b1 {
            out.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(path, &out).expect("write temp lora safetensors");
    }

    /// Tests opening, loading, and applying a safetensors LoRA on aligned and padded ranks.
    fn test_lora_module(
        gpu: *mut Gpu,
        account: *mut MemoryAccount,
        slot: *mut MemorySlot,
        failures: &mut usize,
    ) {
        let a0: Vec<u16> = (0..128 * OUT_K)
            .map(|i| f32_to_bf16(det_val(i as u64 + 1, 0.05)))
            .collect();
        let b0: Vec<u16> = (0..OUT_N * 128)
            .map(|i| f32_to_bf16(det_val(i as u64 + 2, 0.05)))
            .collect();
        let a1: Vec<u16> = (0..32 * OUT_K)
            .map(|i| f32_to_bf16(det_val(i as u64 + 3, 0.05)))
            .collect();
        let b1: Vec<u16> = (0..OUT_N * 32)
            .map(|i| f32_to_bf16(det_val(i as u64 + 4, 0.05)))
            .collect();

        let path = std::env::temp_dir().join(format!(
            "eremite-test-lora-{}.safetensors",
            std::process::id()
        ));
        write_test_lora(&path, &a0, &b0, 8.0, &a1, &b1, 16.0);
        let c_path = CString::new(path.to_string_lossy().as_bytes()).expect("cstr lora path");

        let strength = 0.75_f32;
        // SAFETY: `gpu`, `account`, and `c_path` are valid live arguments.
        let lora = unsafe { minimax_h3_lora_open(gpu, account, c_path.as_ptr(), strength) };
        // SAFETY: `lora` is a live handle returned by `minimax_h3_lora_open`.
        let (max_rank, req_bytes, loaded, db0, rb0) = unsafe {
            (
                minimax_h3_lora_max_rank(lora),
                minimax_h3_lora_required_bytes(lora),
                minimax_h3_lora_load(lora),
                minimax_h3_lora_dit_block(lora, 0),
                minimax_h3_lora_refiner_block(lora, 0),
            )
        };
        record_check(
            failures,
            max_rank == 128,
            "LoRA reports max padded rank 128",
        );
        record_check(
            failures,
            req_bytes > 0,
            "LoRA reports positive required GPU bytes",
        );
        record_check(failures, loaded == 1, "LoRA loads into GPU memory");

        // SAFETY: Block 0 pointers stay valid while `lora` is open.
        let (db0_ok, rb0_ok) = unsafe {
            let db = &*db0;
            let rb = &*rb0;
            (
                db.out_proj.present != 0
                    && db.qkv_proj.present == 0
                    && (db.out_proj.scale - 0.0625).abs() < 1e-6,
                rb.out_proj.present != 0
                    && rb.out_proj.rank == 64
                    && (rb.out_proj.scale - 0.5).abs() < 1e-6,
            )
        };
        record_check(
            failures,
            db0_ok,
            "DiT block 0 out_proj scale is 8/128 = 0.0625",
        );
        record_check(
            failures,
            rb0_ok,
            "TokenRefiner block 0 out_proj pads rank 32 to 64 with scale 16/32",
        );

        let rows = 5usize;
        let padded = TILE_M;
        // SAFETY: `lora` is live and `rows > 0`.
        let ws_bytes = unsafe { minimax_h3_lora_workspace_bytes(lora, rows as c_int) } as usize;
        let mut x = OwnedBuf::alloc(gpu, slot, rows * OUT_K * core::mem::size_of::<f32>());
        let xb = OwnedBuf::alloc(gpu, slot, padded * OUT_K * core::mem::size_of::<u16>());
        let mid = OwnedBuf::alloc(gpu, slot, ws_bytes);
        let mut y_dit = OwnedBuf::alloc(gpu, slot, rows * OUT_N * core::mem::size_of::<f32>());
        let mut y_ref = OwnedBuf::alloc(gpu, slot, rows * OUT_N * core::mem::size_of::<f32>());

        for (i, v) in x.as_mut_slice::<f32>(rows * OUT_K).iter_mut().enumerate() {
            *v = det_val(i as u64 + 50, 0.25);
        }
        y_dit.as_mut_slice::<f32>(rows * OUT_N).fill(1.25);
        y_ref.as_mut_slice::<f32>(rows * OUT_N).fill(-0.5);

        // SAFETY: Applies DiT block 0 with `xb_ready=0`, then reuses `xb` for TokenRefiner block 0.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            minimax_h3_lora_apply(
                lora,
                &raw mut cmd,
                &raw const (*db0).out_proj,
                x.as_ptr(),
                xb.as_ptr(),
                mid.as_ptr(),
                y_dit.as_ptr(),
                rows as c_int,
                0,
            );
            minimax_h3_lora_apply(
                lora,
                &raw mut cmd,
                &raw const (*rb0).out_proj,
                x.as_ptr(),
                xb.as_ptr(),
                mid.as_ptr(),
                y_ref.as_ptr(),
                rows as c_int,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let xp = x.as_slice::<f32>(rows * OUT_K);
        let yd = y_dit.as_slice::<f32>(rows * OUT_N);
        let yr = y_ref.as_slice::<f32>(rows * OUT_N);
        let mut err_dit = 0.0_f32;
        let mut err_ref = 0.0_f32;
        for r in 0..rows {
            let xr = &xp[r * OUT_K..(r + 1) * OUT_K];
            let mut m0 = [0_u16; 128];
            let mut m1 = [0_u16; 32];
            for (j, slot0) in m0.iter_mut().enumerate() {
                let aj = &a0[j * OUT_K..(j + 1) * OUT_K];
                let mut acc = 0.0_f32;
                for (&xv, &av) in xr.iter().zip(aj.iter()) {
                    acc += bf16_to_f32(f32_to_bf16(xv)) * bf16_to_f32(av);
                }
                *slot0 = f32_to_bf16(acc);
            }
            for (j, slot1) in m1.iter_mut().enumerate() {
                let aj = &a1[j * OUT_K..(j + 1) * OUT_K];
                let mut acc = 0.0_f32;
                for (&xv, &av) in xr.iter().zip(aj.iter()) {
                    acc += bf16_to_f32(f32_to_bf16(xv)) * bf16_to_f32(av);
                }
                *slot1 = f32_to_bf16(acc);
            }
            for col in (0..OUT_N).step_by(83) {
                let mut acc0 = 0.0_f32;
                for (j, &mv) in m0.iter().enumerate() {
                    acc0 += bf16_to_f32(mv) * bf16_to_f32(b0[col * 128 + j]);
                }
                let mut acc1 = 0.0_f32;
                for (j, &mv) in m1.iter().enumerate() {
                    acc1 += bf16_to_f32(mv) * bf16_to_f32(b1[col * 32 + j]);
                }
                let ref0 = 1.25 + (0.0625 * strength) * acc0;
                let ref1 = -0.5 + (0.5 * strength) * acc1;
                err_dit = err_dit.max((yd[r * OUT_N + col] - ref0).abs());
                err_ref = err_ref.max((yr[r * OUT_N + col] - ref1).abs());
            }
        }
        record_check(
            failures,
            err_dit < 5e-3,
            "minimax_h3_lora_apply matches CPU ref on aligned rank 128 target",
        );
        record_check(
            failures,
            err_ref < 5e-3,
            "minimax_h3_lora_apply matches CPU ref on padded rank 32 target",
        );

        drop(y_ref);
        drop(y_dit);
        drop(mid);
        drop(xb);
        drop(x);
        // SAFETY: Closes `lora` once after all GPU work referencing it has completed.
        unsafe { minimax_h3_lora_close(lora) };
        let _ = fs::remove_file(&path);
    }

    /// Runs every MiniMax-H3 LoRA GPU check and returns the failure count.
    pub(super) fn run(gpu: *mut Gpu, account: *mut MemoryAccount, slot: *mut MemorySlot) -> usize {
        let mut failures = 0usize;
        test_kernels(
            gpu,
            slot,
            &KernelCase {
                m: 13,
                n: 192,
                k: 256,
                r: 128,
                scale: 1.0,
                label: "LoRA rank 128 scale 1.0 (m=13) matches CPU",
            },
            &mut failures,
        );
        test_kernels(
            gpu,
            slot,
            &KernelCase {
                m: 77,
                n: 256,
                k: 512,
                r: 384,
                scale: 0.0625,
                label: "LoRA fused QKV rank 384 scale 0.0625 (m=77) matches CPU",
            },
            &mut failures,
        );
        test_lora_module(gpu, account, slot, &mut failures);
        failures
    }
}

/// Qwen3-VL text encoder kernel checks ported from `tests/gpu/minimax_h3_qwen.c`.
mod qwen_test {
    use super::{OwnedBuf, bf16_to_f32, copy_param, find_kernel, record_check, rng_float};
    use core::ffi::c_int;
    use eremite_core::gpu::{
        Gpu, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_run_kernel, gpu_select_kernel, gpu_sync,
    };
    use eremite_core::memory::MemorySlot;

    /// Query head count matching `minimax_h3_qwen.metal`.
    const Q_HEADS: usize = 64;
    /// Key/value head count matching `minimax_h3_qwen.metal`.
    const KV_HEADS: usize = 8;
    /// Dimension per attention head.
    const HEAD_DIM: usize = 128;
    /// Number of rotary pairs per head.
    const PAIRS: usize = HEAD_DIM / 2;
    /// Query heads sharing each key/value head.
    const SHARING: usize = Q_HEADS / KV_HEADS;
    /// Combined query projection width.
    const Q_WIDTH: usize = Q_HEADS * HEAD_DIM;
    /// Combined key/value projection width.
    const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
    /// Interleaved MRoPE H/W replacement boundary (`0..60`).
    const MROPE_END: usize = 60;
    /// Padded sequence stride granularity for attention heads.
    const ATTN_PAD: usize = 64;
    /// Threads per threadgroup for RMSNorm.
    const NORM_THREADS: u32 = 256;
    /// Threads per threadgroup for elementwise kernels.
    const ELEM_THREADS: u32 = 256;
    /// Query rows per attention tile. Key and value padding stays at 64 rows.
    const ATTN_ROWS: usize = 32;
    /// A pair of lanes handles each query row.
    const ATTN_THREADS: u32 = 2 * ATTN_ROWS as u32;
    /// RMSNorm variance epsilon.
    const RMS_EPS: f32 = 1e-6;
    /// Maximum absolute error allowed for BF16 causal attention.
    const ATTN_TOL: f32 = 2e-2;
    /// Maximum absolute error allowed for FP32 norms and elementwise kernels.
    const NORM_TOL: f32 = 1e-5;

    /// Parameters passed to `minimax_h3_rmsnorm`.
    #[repr(C)]
    #[allow(dead_code)]
    struct RmsNormParam {
        /// Row width in floats.
        n: u32,
        /// Normalization epsilon.
        eps: f32,
    }

    /// Parameters passed to `minimax_h3_add_indexed`.
    #[repr(C)]
    #[allow(dead_code)]
    struct AddIndexedParam {
        /// Number of indexed rows.
        count: u32,
        /// Width of each row in floats.
        dim: u32,
    }

    /// Parameters passed to `minimax_h3_qwen_heads`.
    #[repr(C)]
    #[allow(dead_code)]
    struct QwenHeadsParam {
        /// Active token count.
        rows: u32,
        /// Padded head sequence stride.
        padded: u32,
        /// Per-head QK RMSNorm epsilon.
        eps: f32,
    }

    /// Parameters passed to `minimax_h3_qwen_attend`.
    #[repr(C)]
    #[allow(dead_code)]
    struct QwenAttendParam {
        /// Active token count.
        rows: u32,
        /// Padded head sequence stride.
        padded: u32,
    }

    /// Tests RMSNorm, SwiGLU, residual add, and DeepStack indexed add.
    fn test_elementwise_and_norm(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_norm = find_kernel(gpu, c"minimax_h3_rmsnorm");
        let k_swiglu = find_kernel(gpu, c"minimax_h3_swiglu");
        let k_add = find_kernel(gpu, c"minimax_h3_add");
        let k_add_idx = find_kernel(gpu, c"minimax_h3_add_indexed");
        let rows = 5usize;
        let dim = 512usize;
        let count = rows * dim;
        let count_u32 = count as u32;
        let mut rng = 0x2468_ACE1_u32;

        let mut x = OwnedBuf::alloc(gpu, slot, count * 4);
        let mut w = OwnedBuf::alloc(gpu, slot, dim * 4);
        let y = OwnedBuf::alloc(gpu, slot, count * 4);
        let mut u = OwnedBuf::alloc(gpu, slot, count * 4);
        let out = OwnedBuf::alloc(gpu, slot, count * 4);
        for i in 0..count {
            x.as_mut_slice::<f32>(count)[i] = rng_float(&mut rng) * 2.0;
            u.as_mut_slice::<f32>(count)[i] = rng_float(&mut rng) * 2.0;
        }
        for v in w.as_mut_slice::<f32>(dim) {
            *v = 0.5 + 0.5 * rng_float(&mut rng);
        }

        let np = RmsNormParam {
            n: dim as u32,
            eps: RMS_EPS,
        };
        // SAFETY: All bound buffers hold `count` or `dim` floats through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_norm);
            gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, w.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, y.as_ptr(), 0);
            copy_param(&raw mut cmd, 3, &np);
            gpu_run_kernel(&raw mut cmd, rows as u32, 1, 1, NORM_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_swiglu);
            gpu_bind_buffer(&raw mut cmd, 0, y.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, u.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, out.as_ptr(), 0);
            copy_param(&raw mut cmd, 3, &count_u32);
            gpu_run_kernel(
                &raw mut cmd,
                count_u32.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let mut norm_ok = true;
        let mut swiglu_ok = true;
        let xf = x.as_slice::<f32>(count);
        let wf = w.as_slice::<f32>(dim);
        let yf = y.as_slice::<f32>(count);
        let uf = u.as_slice::<f32>(count);
        let of = out.as_slice::<f32>(count);
        for r in 0..rows {
            let xr = &xf[r * dim..(r + 1) * dim];
            let ss: f32 = xr.iter().map(|&v| v * v).sum();
            let inv = 1.0 / (ss / dim as f32 + RMS_EPS).sqrt();
            for d in 0..dim {
                let ref_n = wf[d] * (xr[d] * inv);
                if (yf[r * dim + d] - ref_n).abs() > NORM_TOL {
                    norm_ok = false;
                }
                let ref_s = ref_n / (1.0 + (-ref_n).exp()) * uf[r * dim + d];
                if (of[r * dim + d] - ref_s).abs() > NORM_TOL {
                    swiglu_ok = false;
                }
            }
        }
        record_check(failures, norm_ok, "Qwen3-VL RMSNorm matches CPU reference");
        record_check(failures, swiglu_ok, "Qwen3-VL SwiGLU matches CPU reference");

        let mut src = OwnedBuf::alloc(gpu, slot, 2 * dim * 4);
        let mut idx = OwnedBuf::alloc(gpu, slot, 2 * core::mem::size_of::<c_int>());
        let targets: [c_int; 2] = [1, 4];
        idx.as_mut_slice::<c_int>(2).copy_from_slice(&targets);
        src.as_mut_slice::<f32>(2 * dim).fill(3.25);
        let x_before = x.as_slice::<f32>(count).to_vec();

        let dp = AddIndexedParam {
            count: 2,
            dim: dim as u32,
        };
        // SAFETY: `targets` are valid row indices within `0..rows` and buffers live past `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_add);
            gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, u.as_ptr(), 0);
            copy_param(&raw mut cmd, 2, &count_u32);
            gpu_run_kernel(
                &raw mut cmd,
                count_u32.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_add_idx);
            gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, src.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, idx.as_ptr(), 0);
            copy_param(&raw mut cmd, 3, &dp);
            gpu_run_kernel(&raw mut cmd, (dim / 64) as u32, 2, 1, 64, 1, 1);
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let x_after = x.as_slice::<f32>(count);
        let mut add_ok = true;
        for r in 0..rows {
            let bonus = if r == 1 || r == 4 { 3.25 } else { 0.0 };
            for d in 0..dim {
                let ref_val = x_before[r * dim + d] + uf[r * dim + d] + bonus;
                if (x_after[r * dim + d] - ref_val).abs() > NORM_TOL {
                    add_ok = false;
                }
            }
        }
        record_check(
            failures,
            add_ok,
            "residual add and DeepStack indexed add match CPU reference",
        );
    }

    /// Tests QK-Norm with interleaved 3D MRoPE and causal 64/8 GQA FlashAttention.
    fn test_heads_and_attention(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_heads = find_kernel(gpu, c"minimax_h3_qwen_heads");
        let k_attend = find_kernel(gpu, c"minimax_h3_qwen_attend");
        let seq_len = 137usize;
        let padded = seq_len.div_ceil(ATTN_PAD) * ATTN_PAD;
        let mut rng = 0x1357_9BDF_u32;

        let mut q = OwnedBuf::alloc(gpu, slot, seq_len * Q_WIDTH * 4);
        let mut k = OwnedBuf::alloc(gpu, slot, seq_len * KV_WIDTH * 4);
        let mut v = OwnedBuf::alloc(gpu, slot, seq_len * KV_WIDTH * 4);
        let mut qn = OwnedBuf::alloc(gpu, slot, HEAD_DIM * 4);
        let mut kn = OwnedBuf::alloc(gpu, slot, HEAD_DIM * 4);
        let mut inv = OwnedBuf::alloc(gpu, slot, PAIRS * 4);
        let mut pos = OwnedBuf::alloc(gpu, slot, seq_len * 3 * core::mem::size_of::<c_int>());
        let qh = OwnedBuf::alloc(gpu, slot, Q_HEADS * padded * HEAD_DIM * 2);
        let kh = OwnedBuf::alloc(gpu, slot, KV_HEADS * padded * HEAD_DIM * 2);
        let vh = OwnedBuf::alloc(gpu, slot, KV_HEADS * padded * HEAD_DIM * 2);
        let out = OwnedBuf::alloc(gpu, slot, seq_len * Q_WIDTH * 4);

        for qv in q.as_mut_slice::<f32>(seq_len * Q_WIDTH) {
            *qv = rng_float(&mut rng);
        }
        for i in 0..seq_len * KV_WIDTH {
            k.as_mut_slice::<f32>(seq_len * KV_WIDTH)[i] = rng_float(&mut rng);
            v.as_mut_slice::<f32>(seq_len * KV_WIDTH)[i] = rng_float(&mut rng);
        }
        for i in 0..HEAD_DIM {
            qn.as_mut_slice::<f32>(HEAD_DIM)[i] = 0.7 + 0.3 * rng_float(&mut rng);
            kn.as_mut_slice::<f32>(HEAD_DIM)[i] = 0.7 + 0.3 * rng_float(&mut rng);
        }
        for (i, iv) in inv.as_mut_slice::<f32>(PAIRS).iter_mut().enumerate() {
            *iv = (1.0 / 5_000_000.0_f64.powf((2 * i) as f64 / HEAD_DIM as f64)) as f32;
        }
        let pos_mut = pos.as_mut_slice::<c_int>(seq_len * 3);
        for r in 0..seq_len {
            pos_mut[3 * r] = r as c_int;
            pos_mut[3 * r + 1] = (r * 2 + 5) as c_int;
            pos_mut[3 * r + 2] = (r * 3 + 11) as c_int;
        }

        let hp = QwenHeadsParam {
            rows: seq_len as u32,
            padded: padded as u32,
            eps: RMS_EPS,
        };
        let ap = QwenAttendParam {
            rows: seq_len as u32,
            padded: padded as u32,
        };
        // SAFETY: All bound buffers cover `padded` head rows and live past `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, q.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, k.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, v.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, qn.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, kn.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, inv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, pos.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 7, qh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 8, kh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 9, vh.as_ptr(), 0);
            copy_param(&raw mut cmd, 10, &hp);
            gpu_run_kernel(
                &raw mut cmd,
                (Q_HEADS + 2 * KV_HEADS) as u32,
                padded as u32,
                1,
                PAIRS as u32,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, qh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, kh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, vh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, out.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &ap);
            gpu_run_kernel(
                &raw mut cmd,
                (seq_len.div_ceil(ATTN_ROWS) * Q_HEADS) as u32,
                1,
                1,
                ATTN_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let mut mrope_ok = true;
        let qh16 = qh.as_slice::<u16>(Q_HEADS * padded * HEAD_DIM);
        let kh16 = kh.as_slice::<u16>(KV_HEADS * padded * HEAD_DIM);
        let vh16 = vh.as_slice::<u16>(KV_HEADS * padded * HEAD_DIM);
        let qf = q.as_slice::<f32>(seq_len * Q_WIDTH);
        let kf = k.as_slice::<f32>(seq_len * KV_WIDTH);
        let qnf = qn.as_slice::<f32>(HEAD_DIM);
        let knf = kn.as_slice::<f32>(HEAD_DIM);
        let invf = inv.as_slice::<f32>(PAIRS);
        let pos_i = pos.as_slice::<c_int>(seq_len * 3);

        for r in (0..seq_len).step_by(17) {
            for h in (0..Q_HEADS).step_by(13) {
                let src = &qf[r * Q_WIDTH + h * HEAD_DIM..r * Q_WIDTH + (h + 1) * HEAD_DIM];
                let ss: f32 = src.iter().map(|&val| val * val).sum();
                let inv_r = 1.0 / (ss / HEAD_DIM as f32 + RMS_EPS).sqrt();
                let dst = &qh16[(h * padded + r) * HEAD_DIM..(h * padded + r + 1) * HEAD_DIM];
                for t in 0..PAIRS {
                    let a = qnf[t] * (src[t] * inv_r);
                    let b = qnf[t + PAIRS] * (src[t + PAIRS] * inv_r);
                    let axis = if t < MROPE_END && t % 3 == 1 {
                        1
                    } else if t < MROPE_END && t % 3 == 2 {
                        2
                    } else {
                        0
                    };
                    let angle = pos_i[3 * r + axis] as f32 * invf[t];
                    let ra = a * angle.cos() - b * angle.sin();
                    let rb = b * angle.cos() + a * angle.sin();
                    if (bf16_to_f32(dst[t]) - ra).abs() > 2e-2
                        || (bf16_to_f32(dst[t + PAIRS]) - rb).abs() > 2e-2
                    {
                        mrope_ok = false;
                    }
                }
            }
            for h in (0..KV_HEADS).step_by(3) {
                let src = &kf[r * KV_WIDTH + h * HEAD_DIM..r * KV_WIDTH + (h + 1) * HEAD_DIM];
                let ss: f32 = src.iter().map(|&val| val * val).sum();
                let inv_r = 1.0 / (ss / HEAD_DIM as f32 + RMS_EPS).sqrt();
                let dst = &kh16[(h * padded + r) * HEAD_DIM..(h * padded + r + 1) * HEAD_DIM];
                for t in 0..PAIRS {
                    let a = knf[t] * (src[t] * inv_r);
                    let b = knf[t + PAIRS] * (src[t + PAIRS] * inv_r);
                    let axis = if t < MROPE_END && t % 3 == 1 {
                        1
                    } else if t < MROPE_END && t % 3 == 2 {
                        2
                    } else {
                        0
                    };
                    let angle = pos_i[3 * r + axis] as f32 * invf[t];
                    let ra = a * angle.cos() - b * angle.sin();
                    let rb = b * angle.cos() + a * angle.sin();
                    if (bf16_to_f32(dst[t]) - ra).abs() > 2e-2
                        || (bf16_to_f32(dst[t + PAIRS]) - rb).abs() > 2e-2
                    {
                        mrope_ok = false;
                    }
                }
            }
        }
        for r in seq_len..padded {
            if qh16[r * HEAD_DIM] != 0 || kh16[r * HEAD_DIM] != 0 || vh16[r * HEAD_DIM] != 0 {
                mrope_ok = false;
            }
        }
        record_check(
            failures,
            mrope_ok,
            "Qwen3-VL QK-Norm and interleaved 3D MRoPE match CPU reference",
        );

        let mut attn_ok = true;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let mut scores = [0.0_f32; 256];
        let outf = out.as_slice::<f32>(seq_len * Q_WIDTH);
        let check_heads = [0usize, 7, 31, 63];
        // Probe both sides of the query and key boundaries of the causal mask.
        let check_rows = [0usize, 1, 15, 31, 32, 33, 63, 64, 70, 95, 96, 127, 128, 136];
        for h in check_heads {
            let kv = h / SHARING;
            for r in check_rows {
                let qr = &qh16[(h * padded + r) * HEAD_DIM..(h * padded + r + 1) * HEAD_DIM];
                let mut max_s = f32::NEG_INFINITY;
                for (j, sc) in scores[..=r].iter_mut().enumerate() {
                    let kr = &kh16[(kv * padded + j) * HEAD_DIM..(kv * padded + j + 1) * HEAD_DIM];
                    let mut dot = 0.0_f32;
                    for (&qv, &kv_val) in qr.iter().zip(kr.iter()) {
                        dot += bf16_to_f32(qv) * bf16_to_f32(kv_val);
                    }
                    *sc = dot * scale;
                    if *sc > max_s {
                        max_s = *sc;
                    }
                }
                let mut denom = 0.0_f32;
                for sc in &mut scores[..=r] {
                    *sc = (*sc - max_s).exp();
                    denom += *sc;
                }
                let got_row = &outf[r * Q_WIDTH + h * HEAD_DIM..r * Q_WIDTH + (h + 1) * HEAD_DIM];
                for (d, &got_v) in got_row.iter().enumerate() {
                    let mut acc = 0.0_f32;
                    for (j, &sc) in scores[..=r].iter().enumerate() {
                        acc += sc * bf16_to_f32(vh16[(kv * padded + j) * HEAD_DIM + d]);
                    }
                    let ref_val = acc / denom;
                    if !got_v.is_finite() || (got_v - ref_val).abs() > ATTN_TOL {
                        attn_ok = false;
                    }
                }
            }
        }
        record_check(
            failures,
            attn_ok,
            "Qwen3-VL causal 64/8 GQA FlashAttention matches CPU reference",
        );
    }

    /// Runs every Qwen3-VL text encoder GPU check and returns the failure count.
    pub(super) fn run(gpu: *mut Gpu, slot: *mut MemorySlot) -> usize {
        let mut failures = 0usize;
        test_elementwise_and_norm(gpu, slot, &mut failures);
        test_heads_and_attention(gpu, slot, &mut failures);
        failures
    }
}

/// Qwen3-VL vision sizing and kernel checks ported from `tests/gpu/minimax_h3_vision.c`.
mod vision_test {
    use super::{
        OwnedBuf, bf16_to_f32, copy_param, f32_to_bf16, find_kernel, record_check, rng_float,
    };
    use core::ffi::c_int;
    use eremite_core::gpu::{
        Gpu, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_run_kernel, gpu_select_kernel, gpu_sync,
    };
    use eremite_core::memory::MemorySlot;
    use eremite_core::model::minimax_h3::vision_encoder::{
        minimax_h3_vae_ref_size, minimax_h3_vision_ref_size,
    };

    unsafe extern "C" {
        /// Computes the single-precision Gauss error function from libm.
        fn erff(x: f32) -> f32;
    }

    /// Vision hidden width matching `minimax_h3_vision.metal`.
    const VIS_DIM: usize = 1152;
    /// Vision attention head count.
    const VIS_HEADS: usize = 16;
    /// Active dimension per vision head.
    const VIS_HEAD_DIM: usize = 72;
    /// Half of one active vision head width.
    const VIS_HALF_HEAD: usize = 36;
    /// Number of 1D rotary frequencies per spatial axis.
    const VIS_FREQS: usize = 18;
    /// Padded head width used by vision FlashAttention.
    const VIS_PAD_HEAD: usize = 128;
    /// Side length of the learned 48x48 position embedding grid.
    const VIS_POS_SIDE: usize = 48;
    /// Total entries in the learned position embedding grid (`48 * 48`).
    const VIS_POS_ENTRIES: usize = 2304;
    /// Combined QKV projection width (`3 * VIS_DIM`).
    const VIS_QKV_WIDTH: usize = 3 * VIS_DIM;
    /// Sequence tile height for vision FlashAttention.
    const TILE_M: usize = 64;
    /// Rows per vision query tile, independent of key padding.
    const ATTN_ROWS: usize = 32;
    /// A pair of lanes handles each vision query row.
    const ATTN_THREADS: u32 = 2 * ATTN_ROWS as u32;
    /// Threads per threadgroup for vision head packing and 2D RoPE.
    const HEADS_THREADS: u32 = 64;
    /// Threads per threadgroup for GELU kernels.
    const ELEM_THREADS: u32 = 256;
    /// Threads per threadgroup for bilinear position embedding addition.
    const GRID2D_THREADS: u32 = 32;
    /// Maximum absolute error allowed for FP32 vision kernels.
    const FP32_TOL: f32 = 1e-4;
    /// Maximum absolute error allowed for BF16 head packing and 2D RoPE.
    const BF16_TOL: f32 = 5e-2;

    /// Parameters passed to `minimax_h3_vis_pos_add`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VisPosAddParam {
        /// Patch grid height.
        grid_h: u32,
        /// Patch grid width.
        grid_w: u32,
    }

    /// Parameters passed to `minimax_h3_vis_heads`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VisHeadsParam {
        /// Patch token count.
        rows: u32,
        /// Padded sequence head stride.
        padded: u32,
        /// Patch grid height.
        grid_h: u32,
        /// Patch grid width.
        grid_w: u32,
    }

    /// Parameters passed to `minimax_h3_vis_attend`.
    #[repr(C)]
    #[allow(dead_code)]
    struct VisAttendParam {
        /// Patch token count.
        rows: u32,
        /// Padded sequence head stride.
        padded: u32,
    }

    /// Tests Qwen3-VL vision and VAE reference sizing helpers.
    fn test_ref_sizes(failures: &mut usize) {
        let mut w: c_int = 0;
        let mut h: c_int = 0;
        // SAFETY: Passes valid writable stack integers and positive input dimensions.
        unsafe {
            minimax_h3_vision_ref_size(1024, 1024, &raw mut w, &raw mut h);
        }
        record_check(
            failures,
            w == 1024 && h == 1024,
            "1024x1024 keeps exact 1024x1024 vision size",
        );

        // SAFETY: Valid writable stack integers and positive dimensions.
        unsafe {
            minimax_h3_vision_ref_size(4096, 2048, &raw mut w, &raw mut h);
        }
        record_check(
            failures,
            w == 2048 && h == 1024,
            "4096x2048 scales short edge to 1024 for vision (2048x1024)",
        );

        // SAFETY: Valid writable stack integers and positive dimensions.
        unsafe {
            minimax_h3_vae_ref_size(4096, 2048, &raw mut w, &raw mut h);
        }
        record_check(
            failures,
            w == 4096 && h == 2048,
            "4096x2048 keeps short edge at 2048 for VAE (4096x2048)",
        );

        // SAFETY: Valid writable stack integers and positive dimensions.
        unsafe {
            minimax_h3_vae_ref_size(6000, 3000, &raw mut w, &raw mut h);
        }
        record_check(
            failures,
            w == 4096 && h == 2048,
            "6000x3000 clamps VAE short edge down to 2048 (4096x2048)",
        );

        // SAFETY: Valid writable stack integers and positive dimensions.
        unsafe {
            minimax_h3_vae_ref_size(512, 768, &raw mut w, &raw mut h);
        }
        record_check(
            failures,
            w == 1024 && h == 1536,
            "512x768 scales VAE short edge up to 1024 (1024x1536)",
        );

        // SAFETY: Valid writable stack integers and positive dimensions.
        unsafe {
            minimax_h3_vision_ref_size(20_000, 1000, &raw mut w, &raw mut h);
        }
        record_check(
            failures,
            w % 32 == 0 && h % 32 == 0 && i64::from(w) * i64::from(h) <= 12_845_056,
            "extreme aspect ratio stays 32-aligned within smart_resize max_pixels",
        );
    }

    /// Tests `minimax_h3_vis_pos_add` on a non-square `6x8` patch grid.
    fn test_pos_add(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_pos = find_kernel(gpu, c"minimax_h3_vis_pos_add");
        let gh = 6usize;
        let gw = 8usize;
        let tokens = gh * gw;
        let mut rng = 0x1357_2468_u32;

        let mut x = OwnedBuf::alloc(gpu, slot, tokens * VIS_DIM * core::mem::size_of::<f32>());
        let mut pe = OwnedBuf::alloc(
            gpu,
            slot,
            VIS_POS_ENTRIES * VIS_DIM * core::mem::size_of::<u16>(),
        );
        let mut x0 = vec![0.0_f32; tokens * VIS_DIM];
        for (dst0, dst_g) in x0
            .iter_mut()
            .zip(x.as_mut_slice::<f32>(tokens * VIS_DIM).iter_mut())
        {
            let v = rng_float(&mut rng);
            *dst0 = v;
            *dst_g = v;
        }
        for p in pe.as_mut_slice::<u16>(VIS_POS_ENTRIES * VIS_DIM) {
            *p = f32_to_bf16(0.5 * rng_float(&mut rng));
        }

        let p = VisPosAddParam {
            grid_h: gh as u32,
            grid_w: gw as u32,
        };
        // SAFETY: Bound buffers cover `tokens * VIS_DIM` and `48*48 * VIS_DIM`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_pos);
            gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, pe.as_ptr(), 0);
            copy_param(&raw mut cmd, 2, &p);
            gpu_run_kernel(
                &raw mut cmd,
                (VIS_DIM as u32).div_ceil(GRID2D_THREADS),
                tokens as u32,
                1,
                GRID2D_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let xp = x.as_slice::<f32>(tokens * VIS_DIM);
        let pep = pe.as_slice::<u16>(VIS_POS_ENTRIES * VIS_DIM);
        let mut worst = 0.0_f32;
        let mw = gw / 2;
        for tok in 0..tokens {
            let blk = tok / 4;
            let sub = tok % 4;
            let r = (blk / mw) * 2 + (sub / 2);
            let c = (blk % mw) * 2 + (sub % 2);
            let fh = r as f32 * (VIS_POS_SIDE - 1) as f32 / (gh - 1) as f32;
            let fw = c as f32 * (VIS_POS_SIDE - 1) as f32 / (gw - 1) as f32;
            let h0 = fh as usize;
            let w0 = fw as usize;
            let h1 = (h0 + 1).min(VIS_POS_SIDE - 1);
            let w1 = (w0 + 1).min(VIS_POS_SIDE - 1);
            let dh = fh - h0 as f32;
            let dw = fw - w0 as f32;
            for d in 0..VIS_DIM {
                let v00 = bf16_to_f32(pep[(h0 * VIS_POS_SIDE + w0) * VIS_DIM + d]);
                let v01 = bf16_to_f32(pep[(h0 * VIS_POS_SIDE + w1) * VIS_DIM + d]);
                let v10 = bf16_to_f32(pep[(h1 * VIS_POS_SIDE + w0) * VIS_DIM + d]);
                let v11 = bf16_to_f32(pep[(h1 * VIS_POS_SIDE + w1) * VIS_DIM + d]);
                let ref_val = x0[tok * VIS_DIM + d]
                    + (1.0 - dh) * (1.0 - dw) * v00
                    + (1.0 - dh) * dw * v01
                    + dh * (1.0 - dw) * v10
                    + dh * dw * v11;
                worst = worst.max((xp[tok * VIS_DIM + d] - ref_val).abs());
            }
        }
        record_check(
            failures,
            worst < FP32_TOL,
            "minimax_h3_vis_pos_add matches bilinear 48x48 CPU reference",
        );
    }

    /// Tests `minimax_h3_gelu_tanh` and `minimax_h3_gelu_exact` across `[-100, 100]`.
    fn test_gelu(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_tanh = find_kernel(gpu, c"minimax_h3_gelu_tanh");
        let k_exact = find_kernel(gpu, c"minimax_h3_gelu_exact");
        let n = 1025usize;
        let n_u32 = n as u32;
        let mut a = OwnedBuf::alloc(gpu, slot, n * core::mem::size_of::<f32>());
        let mut b = OwnedBuf::alloc(gpu, slot, n * core::mem::size_of::<f32>());
        let mut orig = vec![0.0_f32; n];
        for (i, ov) in orig.iter_mut().enumerate() {
            let v = -100.0 + 200.0 * i as f32 / (n - 1) as f32;
            *ov = v;
            a.as_mut_slice::<f32>(n)[i] = v;
            b.as_mut_slice::<f32>(n)[i] = v;
        }

        // SAFETY: Both buffers hold `n` floats and remain live through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_tanh);
            gpu_bind_buffer(&raw mut cmd, 0, a.as_ptr(), 0);
            copy_param(&raw mut cmd, 1, &n_u32);
            gpu_run_kernel(
                &raw mut cmd,
                n_u32.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_exact);
            gpu_bind_buffer(&raw mut cmd, 0, b.as_ptr(), 0);
            copy_param(&raw mut cmd, 1, &n_u32);
            gpu_run_kernel(
                &raw mut cmd,
                n_u32.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let ap = a.as_slice::<f32>(n);
        let bp = b.as_slice::<f32>(n);
        let sqrt_2_over_pi = core::f64::consts::FRAC_2_PI.sqrt() as f32;
        let mut worst_t = 0.0_f32;
        let mut worst_e = 0.0_f32;
        let mut finite_t = true;
        let mut finite_e = true;
        for ((&x, &av), &bv) in orig.iter().zip(ap.iter()).zip(bp.iter()) {
            let rt = 0.5 * x * (1.0 + (sqrt_2_over_pi * (x + 0.044_715 * x * x * x)).tanh());
            // SAFETY: `erff` is a pure libm function taking any `f32`.
            let erf_v = unsafe { erff(x * core::f32::consts::FRAC_1_SQRT_2) };
            let re = 0.5 * x * (1.0 + erf_v);
            if !av.is_finite() {
                finite_t = false;
            }
            if !bv.is_finite() {
                finite_e = false;
            }
            worst_t = worst_t.max((av - rt).abs());
            worst_e = worst_e.max((bv - re).abs());
        }
        record_check(
            failures,
            finite_t && worst_t < FP32_TOL,
            "minimax_h3_gelu_tanh matches CPU reference across [-100, 100]",
        );
        record_check(
            failures,
            finite_e && worst_e < FP32_TOL,
            "minimax_h3_gelu_exact matches libm erff GELU across [-100, 100]",
        );
    }

    /// Tests `minimax_h3_vis_heads` and `minimax_h3_vis_attend` on a `10x14` grid (`140` tokens).
    fn test_heads_and_attend(gpu: *mut Gpu, slot: *mut MemorySlot, failures: &mut usize) {
        let k_heads = find_kernel(gpu, c"minimax_h3_vis_heads");
        let k_attend = find_kernel(gpu, c"minimax_h3_vis_attend");
        let gh = 10usize;
        let gw = 14usize;
        let rows = gh * gw;
        let padded = rows.div_ceil(TILE_M) * TILE_M;
        let mut rng = 0x2468_1357_u32;

        let mut qkv = OwnedBuf::alloc(
            gpu,
            slot,
            rows * VIS_QKV_WIDTH * core::mem::size_of::<f32>(),
        );
        let mut inv = OwnedBuf::alloc(gpu, slot, VIS_FREQS * core::mem::size_of::<f32>());
        let head_elems = VIS_HEADS * padded * VIS_PAD_HEAD;
        let qh = OwnedBuf::alloc(gpu, slot, head_elems * core::mem::size_of::<u16>());
        let kh = OwnedBuf::alloc(gpu, slot, head_elems * core::mem::size_of::<u16>());
        let vh = OwnedBuf::alloc(gpu, slot, head_elems * core::mem::size_of::<u16>());
        let out = OwnedBuf::alloc(gpu, slot, rows * VIS_DIM * core::mem::size_of::<f32>());

        for v in qkv.as_mut_slice::<f32>(rows * VIS_QKV_WIDTH) {
            *v = 0.5 * rng_float(&mut rng);
        }
        for (i, iv) in inv.as_mut_slice::<f32>(VIS_FREQS).iter_mut().enumerate() {
            *iv = (1.0 / 10_000.0_f64.powf(i as f64 / VIS_FREQS as f64)) as f32;
        }

        let hp = VisHeadsParam {
            rows: rows as u32,
            padded: padded as u32,
            grid_h: gh as u32,
            grid_w: gw as u32,
        };
        let ap = VisAttendParam {
            rows: rows as u32,
            padded: padded as u32,
        };
        // SAFETY: All bound buffers cover padded head layouts and remain live past `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, qkv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, inv.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, qh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, kh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, vh.as_ptr(), 0);
            copy_param(&raw mut cmd, 5, &hp);
            gpu_run_kernel(
                &raw mut cmd,
                (3 * VIS_HEADS) as u32,
                padded as u32,
                1,
                HEADS_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, qh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, kh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, vh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, out.as_ptr(), 0);
            copy_param(&raw mut cmd, 4, &ap);
            gpu_run_kernel(
                &raw mut cmd,
                (rows.div_ceil(ATTN_ROWS) * VIS_HEADS) as u32,
                1,
                1,
                ATTN_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(gpu);
        }

        let qkvp = qkv.as_slice::<f32>(rows * VIS_QKV_WIDTH);
        let invp = inv.as_slice::<f32>(VIS_FREQS);
        let qhp = qh.as_slice::<u16>(head_elems);
        let khp = kh.as_slice::<u16>(head_elems);
        let vhp = vh.as_slice::<u16>(head_elems);
        let mut worst_h = 0.0_f32;
        let mut pad_ok = true;
        let mw = gw / 2;
        for h in 0..VIS_HEADS {
            for r in 0..padded {
                let base = (h * padded + r) * VIS_PAD_HEAD;
                if r >= rows {
                    for d in 0..VIS_PAD_HEAD {
                        pad_ok &= qhp[base + d] == 0 && khp[base + d] == 0 && vhp[base + d] == 0;
                    }
                    continue;
                }
                for d in VIS_HEAD_DIM..VIS_PAD_HEAD {
                    pad_ok &= qhp[base + d] == 0 && khp[base + d] == 0 && vhp[base + d] == 0;
                }
                let blk = r / 4;
                let sub = r % 4;
                let ri = (blk / mw) * 2 + (sub / 2);
                let ci = (blk % mw) * 2 + (sub % 2);
                let vs = &qkvp[r * VIS_QKV_WIDTH + 2 * VIS_DIM + h * VIS_HEAD_DIM
                    ..r * VIS_QKV_WIDTH + 2 * VIS_DIM + (h + 1) * VIS_HEAD_DIM];
                for (d, &vval) in vs.iter().enumerate() {
                    worst_h = worst_h.max((bf16_to_f32(vhp[base + d]) - vval).abs());
                }
                for kind in 0..2 {
                    let src = &qkvp[r * VIS_QKV_WIDTH + kind * VIS_DIM + h * VIS_HEAD_DIM
                        ..r * VIS_QKV_WIDTH + kind * VIS_DIM + (h + 1) * VIS_HEAD_DIM];
                    let got = if kind == 0 {
                        &qhp[base..base + VIS_HEAD_DIM]
                    } else {
                        &khp[base..base + VIS_HEAD_DIM]
                    };
                    for i in 0..VIS_HALF_HEAD {
                        let coord = if i < VIS_FREQS { ri as f32 } else { ci as f32 };
                        let fi = if i < VIS_FREQS { i } else { i - VIS_FREQS };
                        let ang = coord * invp[fi];
                        let (sn, cs) = ang.sin_cos();
                        let r0 = src[i] * cs - src[i + VIS_HALF_HEAD] * sn;
                        let r1 = src[i + VIS_HALF_HEAD] * cs + src[i] * sn;
                        worst_h = worst_h.max((bf16_to_f32(got[i]) - r0).abs());
                        worst_h = worst_h.max((bf16_to_f32(got[i + VIS_HALF_HEAD]) - r1).abs());
                    }
                }
            }
        }
        record_check(
            failures,
            pad_ok && worst_h < BF16_TOL,
            "minimax_h3_vis_heads 2D RoPE and 72->128 padding match CPU reference",
        );

        let op = out.as_slice::<f32>(rows * VIS_DIM);
        let scale = 1.0 / (VIS_HEAD_DIM as f32).sqrt();
        let mut worst_a = 0.0_f32;
        let check_heads = [0usize, 7, 15];
        let mut scores = [0.0_f32; 140];
        for h in check_heads {
            for q in 0..rows {
                let mut mx = f32::NEG_INFINITY;
                let qbase = (h * padded + q) * VIS_PAD_HEAD;
                for (k, sc) in scores.iter_mut().enumerate() {
                    let kbase = (h * padded + k) * VIS_PAD_HEAD;
                    let mut dot = 0.0_f32;
                    for d in 0..VIS_HEAD_DIM {
                        dot += bf16_to_f32(qhp[qbase + d]) * bf16_to_f32(khp[kbase + d]);
                    }
                    *sc = dot * scale;
                    if *sc > mx {
                        mx = *sc;
                    }
                }
                let mut sum = 0.0_f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                for d in 0..VIS_HEAD_DIM {
                    let mut acc = 0.0_f32;
                    for (k, &sc) in scores.iter().enumerate() {
                        let vbase = (h * padded + k) * VIS_PAD_HEAD;
                        acc += sc * bf16_to_f32(vhp[vbase + d]);
                    }
                    let ref_val = acc / sum;
                    let got = op[q * VIS_DIM + h * VIS_HEAD_DIM + d];
                    worst_a = worst_a.max((got - ref_val).abs());
                }
            }
        }
        record_check(
            failures,
            op.iter().all(|x| x.is_finite()) && worst_a < 2e-2,
            "minimax_h3_vis_attend bidirectional 16-head FlashAttention matches CPU",
        );
    }

    /// Runs every MiniMax-H3 vision encoder sizing and GPU check and returns the failure count.
    pub(super) fn run(gpu: *mut Gpu, slot: *mut MemorySlot) -> usize {
        let mut failures = 0usize;
        test_ref_sizes(&mut failures);
        test_pos_add(gpu, slot, &mut failures);
        test_gelu(gpu, slot, &mut failures);
        test_heads_and_attend(gpu, slot, &mut failures);
        failures
    }
}

/// Runs MiniMax-H3 NVFP4, ConvRot INT8, fused ConvRot, and INT8 embedding Metal GPU checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_minimax_h3_quant() {
    let memory = memory_new();
    let mut account = MemoryAccount::default();
    // SAFETY: Initializes a fresh account and retrieves the memory controller's shared slot.
    let slot = unsafe {
        memory_account_init(
            memory,
            &raw mut account,
            c"minimax-h3-quant-test".as_ptr(),
            0,
        );
        memory_shared(memory)
    };
    let gpu = open_gpu();
    let failures = quant_test::run(gpu, &raw mut account, slot);
    // SAFETY: All GPU buffers and weight groups are released before freeing `memory`.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_free(memory);
    }
    assert_eq!(failures, 0, "minimax_h3_quant: {failures} check(s) failed");
}

/// Runs MiniMax-H3 runtime BF16 LoRA kernel and safetensors loader Metal GPU checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_minimax_h3_lora() {
    let mem = memory_new();
    let mut account = MemoryAccount::default();
    // SAFETY: Initializes a budgeted account and retrieves the shared slot.
    let slot = unsafe {
        memory_account_init(
            mem,
            &raw mut account,
            c"minimax-h3-lora-test".as_ptr(),
            lora_test::TEST_BUDGET_BYTES,
        );
        memory_shared(mem)
    };
    let gpu = open_gpu();
    let failures = lora_test::run(gpu, &raw mut account, slot);
    // SAFETY: All GPU buffers and LoRA resources are released before freeing `mem`.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_free(mem);
    }
    assert_eq!(failures, 0, "minimax_h3_lora: {failures} check(s) failed");
}

/// Runs MiniMax-H3 Qwen3-VL text encoder Metal GPU kernel checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_minimax_h3_qwen() {
    let memory = memory_new();
    // SAFETY: `memory` is a fresh live controller from `memory_new`.
    let slot = unsafe { memory_shared(memory) };
    let gpu = open_gpu();
    let failures = qwen_test::run(gpu, slot);
    // SAFETY: All GPU buffers have dropped; drain deferred releases and free `memory`.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_free(memory);
    }
    assert_eq!(failures, 0, "minimax_h3_qwen: {failures} check(s) failed");
}

/// Runs MiniMax-H3 Qwen3-VL vision sizing and Metal GPU kernel checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_minimax_h3_vision() {
    let memory = memory_new();
    // SAFETY: `memory` is a fresh live controller from `memory_new`.
    let slot = unsafe { memory_shared(memory) };
    let gpu = open_gpu();
    let failures = vision_test::run(gpu, slot);
    // SAFETY: All GPU buffers have dropped; drain deferred releases and free `memory`.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_free(memory);
    }
    assert_eq!(failures, 0, "minimax_h3_vision: {failures} check(s) failed");
}
