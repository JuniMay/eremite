//! Cooperative stack context switching on `aarch64`.
//!
//! A saved context is a 160-byte frame on its stack holding callee-saved
//! registers `x19`–`x28`, frame pointer `x29`, link register `x30` (at byte 88),
//! and floating-point registers `d8`–`d15`.

#[cfg(target_arch = "aarch64")]
use core::arch::naked_asm;
#[cfg(target_arch = "aarch64")]
use core::ffi::c_void;

/// Saves callee-saved registers onto the current stack, stores the resulting
/// stack pointer into `*save`, switches to `to`, restores its registers, and
/// returns into the resumed context.
///
/// # Safety
/// `save` must be a valid writable pointer and `to` must be a 16-byte-aligned
/// stack frame created by [`context_new`] or a prior [`context_switch`].
#[cfg(target_arch = "aarch64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn context_switch(_save: *mut *mut c_void, _to: *mut c_void) {
    naked_asm!(
        "sub sp, sp, #160",
        "stp x19, x20, [sp, #0]",
        "stp x21, x22, [sp, #16]",
        "stp x23, x24, [sp, #32]",
        "stp x25, x26, [sp, #48]",
        "stp x27, x28, [sp, #64]",
        "stp x29, x30, [sp, #80]",
        "stp d8, d9, [sp, #96]",
        "stp d10, d11, [sp, #112]",
        "stp d12, d13, [sp, #128]",
        "stp d14, d15, [sp, #144]",
        "mov x9, sp",
        "str x9, [x0]",
        "mov sp, x1",
        "ldp x19, x20, [sp, #0]",
        "ldp x21, x22, [sp, #16]",
        "ldp x23, x24, [sp, #32]",
        "ldp x25, x26, [sp, #48]",
        "ldp x27, x28, [sp, #64]",
        "ldp x29, x30, [sp, #80]",
        "ldp d8, d9, [sp, #96]",
        "ldp d10, d11, [sp, #112]",
        "ldp d12, d13, [sp, #128]",
        "ldp d14, d15, [sp, #144]",
        "add sp, sp, #160",
        "ret",
    );
}

/// Initializes a zeroed 160-byte context frame directly below `top` whose
/// saved link register (`x30`) jumps to `entry` on the first switch.
///
/// # Safety
/// `top` must be 16-byte aligned with at least 160 writable bytes below it,
/// and `entry` must never return off the top of the empty stack.
#[cfg(target_arch = "aarch64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn context_new(
    _top: *mut c_void,
    _entry: unsafe extern "C" fn(),
) -> *mut c_void {
    naked_asm!(
        "sub x0, x0, #160",
        "stp xzr, xzr, [x0, #0]",
        "stp xzr, xzr, [x0, #16]",
        "stp xzr, xzr, [x0, #32]",
        "stp xzr, xzr, [x0, #48]",
        "stp xzr, xzr, [x0, #64]",
        "stp xzr, x1, [x0, #80]",
        "stp xzr, xzr, [x0, #96]",
        "stp xzr, xzr, [x0, #112]",
        "stp xzr, xzr, [x0, #128]",
        "stp xzr, xzr, [x0, #144]",
        "ret",
    );
}
