//! Embedded Metal 4.1 shader library concatenated in deterministic header order.

use core::ffi::c_char;

/// Full concatenated Metal source text, shared number formats first.
pub const KERNEL_LIBRARY_SOURCE: &str = concat!(
    include_str!("../kernels/formats.metal"),
    "\n",
    include_str!("../kernels/kernels.metal"),
    "\n",
    include_str!("../kernels/gguf_grids.metal"),
    "\n",
    include_str!("../kernels/gguf.metal"),
    "\n",
    include_str!("../kernels/vision.metal"),
    "\n",
    include_str!("../kernels/lfm3.metal"),
    "\n",
    include_str!("../kernels/lfm3_vision.metal"),
    "\n",
    include_str!("../kernels/lfm3_projector.metal"),
    "\n",
    include_str!("../kernels/minimax_h3_quant.metal"),
    "\n",
    include_str!("../kernels/minimax_h3_qwen.metal"),
    "\n",
    include_str!("../kernels/minimax_h3_vae.metal"),
    "\n",
    include_str!("../kernels/minimax_h3_dit.metal"),
    "\n",
    include_str!("../kernels/minimax_h3_vision.metal"),
    "\n",
    include_str!("../kernels/minimax_h3_audio_vae.metal"),
    "\n",
    include_str!("../kernels/minimax_h3_video_vae.metal"),
    "\n",
    include_str!("../kernels/inkling2.metal"),
    "\n",
    include_str!("../kernels/inkling2_vision.metal"),
    "\n",
    include_str!("../kernels/inkling2_mtp.metal"),
    "\n",
    include_str!("../kernels/nemotron_audio.metal"),
    "\n",
    include_str!("../kernels/nemotron.metal"),
    "\n",
    include_str!("../kernels/qwen4.metal"),
);

/// Returns the full embedded Metal shader library source string.
pub const fn source() -> &'static str {
    KERNEL_LIBRARY_SOURCE
}

/// C-ABI `kernel_library_source()` returning pointer and byte length.
///
/// # Safety
/// `length` must be null or point to a writable `usize`.
pub unsafe extern "C" fn kernel_library_source(length: *mut usize) -> *const c_char {
    if !length.is_null() {
        // SAFETY: Caller supplies a valid writable `length`.
        unsafe { *length = KERNEL_LIBRARY_SOURCE.len() };
    }
    KERNEL_LIBRARY_SOURCE.as_ptr().cast::<c_char>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_kernel_library_is_non_empty_and_preserves_order() {
        let src = source();
        assert!(src.len() > 100_000);
        let fmt_pos = src.find("formats").unwrap_or(0);
        assert!(src[fmt_pos..].contains("mm_bf16"));
        let mut len = 0usize;
        // SAFETY: Valid stack pointer for `len`.
        let ptr_src = unsafe { kernel_library_source(&raw mut len) };
        assert!(!ptr_src.is_null());
        assert_eq!(len, src.len());
    }
}
