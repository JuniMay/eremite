//! Cooperative stackful passes running on guard-paged stacks.
//!
//! A pass runs a callback on its own mapped stack and yields when a wait is not
//! ready so one thread can interleave several passes. All pass operations run
//! on a single engine thread, and raw pointers are used across context switches
//! so no Rust reference stays alive while another stack runs.

use core::ffi::{c_int, c_void};
use core::ptr;

use crate::base::die_msg;
use crate::platform::context::{context_new, context_switch};
#[cfg(any(not(threads_pthread), test))]
use crate::platform::threads::threads_event_signal;
use crate::platform::threads::{ThreadsEvent, threads_event_take, threads_event_wait};

/// Opaque background task group passed to wait helpers under the GCD backend.
#[cfg(not(threads_pthread))]
#[repr(C)]
pub struct ThreadsGroup {
    /// Prevents construction outside C and dispatch APIs.
    _private: [u8; 0],
}

/// Background task group re-exported from the pthread pool backend.
#[cfg(threads_pthread)]
pub use crate::platform::threads::ThreadsGroup;

/// Wait kind for non-GPU, non-read waits and for passes not currently waiting.
pub const PASS_WAIT_OTHER: c_int = 0;
/// Wait kind for GPU completion.
pub const PASS_WAIT_GPU: c_int = 1;
/// Wait kind for disk or background read groups.
pub const PASS_WAIT_READ: c_int = 2;

/// macOS `QOS_CLASS_USER_INTERACTIVE` priority value for group notify delivery.
#[cfg(not(threads_pthread))]
const QOS_CLASS_USER_INTERACTIVE: isize = 33;
/// Immediate non-blocking dispatch group wait timeout (`DISPATCH_TIME_NOW`).
#[cfg(not(threads_pthread))]
const DISPATCH_TIME_NOW: u64 = 0;
/// Unbounded dispatch group wait timeout (`DISPATCH_TIME_FOREVER`).
#[cfg(not(threads_pthread))]
const DISPATCH_TIME_FOREVER: u64 = u64::MAX;

/// Wait condition inspected and blocked on outside the yielding pass.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PassWait {
    /// Non-blocking predicate returning non-zero when the wait finishes, or null.
    pub ready: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    /// Blocking function that waits until the condition finishes, or null.
    pub block: Option<unsafe extern "C" fn(*mut c_void)>,
    /// Opaque pointer passed to `ready`, `block`, and `notify`.
    pub context: *mut c_void,
    /// Classification constant (`PASS_WAIT_OTHER`, `PASS_WAIT_GPU`, or `PASS_WAIT_READ`).
    pub kind: c_int,
    /// Optional callback that arranges for `event` to be signaled on completion.
    pub notify: Option<unsafe extern "C" fn(*mut c_void, *mut ThreadsEvent)>,
}

impl Default for PassWait {
    fn default() -> Self {
        Self {
            ready: None,
            block: None,
            context: ptr::null_mut(),
            kind: PASS_WAIT_OTHER,
            notify: None,
        }
    }
}

/// Caller memory range swapped to hold a pass's own value while that pass runs.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PassVariable {
    /// Base address of the swapped variable.
    pub address: *mut c_void,
    /// Length of the variable in bytes.
    pub bytes: usize,
}

/// Pass owning a guard-paged stack, saved stack pointer, wait state, and swapped variables.
pub struct Pass {
    /// Base address returned by `mmap`, beginning with the inaccessible guard page.
    stack: *mut c_void,
    /// Saved stack pointer while the pass is suspended.
    sp: *mut c_void,
    /// Total mapped bytes including the guard page.
    mapped: usize,
    /// Callback executed on this pass's stack.
    body: unsafe extern "C" fn(*mut c_void),
    /// Opaque argument passed to `body`.
    argument: *mut c_void,
    /// Wait condition active while suspended; `ready` is `None` when not waiting.
    wait: PassWait,
    /// Non-zero after `body` returns.
    ended: c_int,
    /// Copied descriptors of variables swapped on entry and exit.
    variables: Vec<PassVariable>,
    /// Pass-private snapshot of swapped variables while suspended.
    saved: Vec<u8>,
    /// Resumer snapshot of swapped variables while the pass runs.
    outer: Vec<u8>,
    /// Optional callback invoked after each variable swap.
    resumed: Option<unsafe extern "C" fn()>,
}

std::thread_local! {
    /// Currently executing pass on the calling thread, or null outside a resume.
    static RUNNING: core::cell::Cell<*mut Pass> = const { core::cell::Cell::new(ptr::null_mut()) };
    /// Saved stack pointer of the resumer while a pass executes on the calling thread.
    static RESUMER_SP: core::cell::Cell<*mut c_void> = const { core::cell::Cell::new(ptr::null_mut()) };
}

/// Returns the calling thread's running pass pointer, or null outside a resume.
fn current_running() -> *mut Pass {
    RUNNING.with(core::cell::Cell::get)
}

/// Updates the calling thread's running pass pointer.
fn set_current_running(pass: *mut Pass) {
    RUNNING.with(|c| c.set(pass));
}

/// Returns the calling thread's saved resumer stack pointer.
fn current_resumer_sp() -> *mut c_void {
    RESUMER_SP.with(core::cell::Cell::get)
}

/// Returns the raw address of the calling thread's saved resumer stack slot.
fn current_resumer_sp_slot() -> *mut *mut c_void {
    RESUMER_SP.with(core::cell::Cell::as_ptr)
}

/// Optional callback invoked immediately before a pass yields.
#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static mut pass_before_yield: Option<unsafe extern "C" fn()> = None;

#[cfg(not(threads_pthread))]
unsafe extern "C" {
    /// Returns the global GCD queue for the given QoS identifier.
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
    /// Waits on a GCD dispatch group until completion or timeout.
    fn dispatch_group_wait(group: *mut c_void, timeout: u64) -> isize;
    /// Schedules `work(context)` on `queue` once `group` reaches count zero.
    fn dispatch_group_notify_f(
        group: *mut c_void,
        queue: *mut c_void,
        context: *mut c_void,
        work: unsafe extern "C" fn(*mut c_void),
    );
}

#[cfg(threads_pthread)]
#[allow(improper_ctypes)]
unsafe extern "C" {
    /// Returns non-zero when `group`'s active count is zero.
    fn threads_group_done(group: *mut ThreadsGroup) -> c_int;
    /// Blocks until `group`'s active count reaches zero.
    fn threads_group_wait(group: *mut ThreadsGroup);
    /// Signals `event` once `group`'s active count reaches zero.
    fn threads_group_notify(group: *mut ThreadsGroup, event: *mut ThreadsEvent);
}

/// Emits a processor yield hint while polling an unnotified GPU wait.
#[inline]
fn cpu_yield_hint() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `yield` is an unprivileged architectural hint instruction.
    unsafe {
        core::arch::asm!("yield", options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    core::hint::spin_loop();
}

/// Entry trampoline run on a new pass's stack during its first resume.
unsafe extern "C" fn pass_entry() {
    // SAFETY: `RUNNING` points to the live pass resumed by `pass_resume`, and
    // raw pointer access avoids holding references across `body` or `context_switch`.
    unsafe {
        let pass = current_running();
        let body = (*pass).body;
        let argument = (*pass).argument;
        body(argument);
        (*pass).ended = 1;
        context_switch(&raw mut (*pass).sp, current_resumer_sp());
    }
    die_msg("a finished pass was resumed");
}

/// Saves the resumer's variable values and loads the pass's saved values.
unsafe fn swap_variables_in(pass: *mut Pass) {
    // SAFETY: Caller guarantees `pass` and all registered variable ranges are valid and non-overlapping.
    unsafe {
        let count = (*pass).variables.len();
        let vars = (*pass).variables.as_ptr();
        let saved = (*pass).saved.as_ptr();
        let outer = (*pass).outer.as_mut_ptr();
        let mut at = 0usize;
        for i in 0..count {
            let var = *vars.add(i);
            if var.bytes > 0 {
                let dst = var.address.cast::<u8>();
                ptr::copy_nonoverlapping(dst, outer.add(at), var.bytes);
                ptr::copy_nonoverlapping(saved.add(at), dst, var.bytes);
                at += var.bytes;
            }
        }
    }
}

/// Saves the pass's variable values and restores the resumer's values.
unsafe fn swap_variables_out(pass: *mut Pass) {
    // SAFETY: Caller guarantees `pass` and all registered variable ranges are valid and non-overlapping.
    unsafe {
        let count = (*pass).variables.len();
        let vars = (*pass).variables.as_ptr();
        let saved = (*pass).saved.as_mut_ptr();
        let outer = (*pass).outer.as_ptr();
        let mut at = 0usize;
        for i in 0..count {
            let var = *vars.add(i);
            if var.bytes > 0 {
                let dst = var.address.cast::<u8>();
                ptr::copy_nonoverlapping(dst, saved.add(at), var.bytes);
                ptr::copy_nonoverlapping(outer.add(at), dst, var.bytes);
                at += var.bytes;
            }
        }
    }
}

/// Dispatch callback trampoline that signals a `ThreadsEvent`.
#[cfg(not(threads_pthread))]
unsafe extern "C" fn signal_event_trampoline(event: *mut c_void) {
    // SAFETY: Event remains live until signaled per group notify contract.
    unsafe { threads_event_signal(event.cast::<ThreadsEvent>()) };
}

/// Wait predicate checking whether a task group has reached count zero.
unsafe extern "C" fn group_ready(group: *mut c_void) -> c_int {
    #[cfg(not(threads_pthread))]
    // SAFETY: `group` is a live `dispatch_group_t`.
    {
        c_int::from(unsafe { dispatch_group_wait(group, DISPATCH_TIME_NOW) == 0 })
    }
    #[cfg(threads_pthread)]
    // SAFETY: `group` is a live `ThreadsGroup`.
    {
        unsafe { threads_group_done(group.cast::<ThreadsGroup>()) }
    }
}

/// Blocking wait callback waiting until a task group reaches count zero.
unsafe extern "C" fn group_block(group: *mut c_void) {
    #[cfg(not(threads_pthread))]
    // SAFETY: `group` is a live `dispatch_group_t`.
    unsafe {
        let _ = dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    }
    #[cfg(threads_pthread)]
    // SAFETY: `group` is a live `ThreadsGroup`.
    unsafe {
        threads_group_wait(group.cast::<ThreadsGroup>());
    }
}

/// Notification callback asking a task group to signal `event` at count zero.
unsafe extern "C" fn group_notify(group: *mut c_void, event: *mut ThreadsEvent) {
    #[cfg(not(threads_pthread))]
    // SAFETY: `group` is a live `dispatch_group_t` and `event` remains live until signaled.
    unsafe {
        let queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_group_notify_f(
            group,
            queue,
            event.cast::<c_void>(),
            signal_event_trampoline,
        );
    }
    #[cfg(threads_pthread)]
    // SAFETY: `group` and `event` are live objects.
    unsafe {
        threads_group_notify(group.cast::<ThreadsGroup>(), event);
    }
}

/// Allocates a pass with a guard-paged stack of at least `stack_bytes`.
///
/// # Safety
/// `body` must be safe to call with `argument` on the newly mapped stack.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_new(
    body: unsafe extern "C" fn(*mut c_void),
    argument: *mut c_void,
    stack_bytes: usize,
) -> *mut Pass {
    // SAFETY: `getpagesize` is always safe; `mmap` and `mprotect` operate on the new mapping.
    unsafe {
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let bytes = stack_bytes
            .max(1)
            .checked_next_multiple_of(page)
            .and_then(|n| n.checked_add(page))
            .unwrap_or_else(|| die_msg("cannot map a pass's stack"));
        let stack = libc::mmap(
            ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        if stack == libc::MAP_FAILED {
            die_msg("cannot map a pass's stack");
        }
        if libc::mprotect(stack, page, libc::PROT_NONE) != 0 {
            die_msg("cannot protect a pass's stack");
        }
        let top = stack.cast::<u8>().add(bytes).cast::<c_void>();
        let sp = context_new(top, pass_entry);
        Box::into_raw(Box::new(Pass {
            stack,
            sp,
            mapped: bytes,
            body,
            argument,
            wait: PassWait::default(),
            ended: 0,
            variables: Vec::new(),
            saved: Vec::new(),
            outer: Vec::new(),
            resumed: None,
        }))
    }
}

/// Replaces the pass's swapped variable list and copies each variable's current bytes.
///
/// # Safety
/// `pass` must be live and not running; when `count > 0`, `variables` must point to
/// `count` entries whose memory ranges stay valid across every resume of `pass`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_set_variables(
    pass: *mut Pass,
    variables: *const PassVariable,
    count: c_int,
) {
    let n = if count > 0 { count as usize } else { 0 };
    // SAFETY: Caller supplies a valid suspended `pass` and `n` valid descriptors.
    unsafe {
        let list = if n == 0 {
            &[]
        } else {
            core::slice::from_raw_parts(variables, n)
        };
        let mut total = 0usize;
        for var in list {
            total = total
                .checked_add(var.bytes)
                .unwrap_or_else(|| die_msg("out of memory"));
        }
        let mut saved = vec![0u8; total];
        let mut at = 0usize;
        for var in list {
            if var.bytes > 0 {
                ptr::copy_nonoverlapping(
                    var.address.cast::<u8>(),
                    saved.as_mut_ptr().add(at),
                    var.bytes,
                );
                at += var.bytes;
            }
        }
        (*pass).variables = list.to_vec();
        (*pass).saved = saved;
        (*pass).outer = vec![0u8; total];
    }
}

/// Installs an optional callback invoked after each swap of the pass's variables.
///
/// # Safety
/// `pass` must point to a live `Pass`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_set_resume_callback(
    pass: *mut Pass,
    resumed: Option<unsafe extern "C" fn()>,
) {
    // SAFETY: Caller supplies a live `Pass`.
    unsafe {
        (*pass).resumed = resumed;
    }
}

/// Unmaps the pass's stack and frees all memory owned by `pass`.
///
/// # Safety
/// `pass` must be null or a live pointer created for a pass not currently running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_free(pass: *mut Pass) {
    if pass.is_null() {
        return;
    }
    // SAFETY: Single-threaded pass access; reclaims mapping and box once.
    unsafe {
        if current_running() == pass {
            die_msg("a pass cannot free itself");
        }
        let stack = (*pass).stack;
        let mapped = (*pass).mapped;
        libc::munmap(stack, mapped);
        drop(Box::from_raw(pass));
    }
}

/// Runs `pass` until it yields or finishes, returning `1` when finished and `0` when yielded.
///
/// # Safety
/// `pass` must point to a live, unfinished `Pass` on the single engine thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_resume(pass: *mut Pass) -> c_int {
    // SAFETY: Single-threaded cooperative switch; never holds `&mut Pass` across
    // user callbacks or `context_switch`.
    unsafe {
        if !current_running().is_null() {
            die_msg("a pass cannot resume another");
        }
        if (*pass).ended != 0 {
            die_msg("a finished pass was resumed");
        }
        swap_variables_in(pass);
        if let Some(cb) = (*pass).resumed {
            cb();
        }
        (*pass).wait = PassWait::default();
        set_current_running(pass);
        let target_sp = (*pass).sp;
        context_switch(current_resumer_sp_slot(), target_sp);
        set_current_running(ptr::null_mut());
        swap_variables_out(pass);
        if let Some(cb) = (*pass).resumed {
            cb();
        }
        (*pass).ended
    }
}

/// Returns non-zero if `pass` can continue without blocking.
///
/// # Safety
/// `pass` must point to a live `Pass`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_ready(pass: *const Pass) -> c_int {
    // SAFETY: Copies callback and context before invocation because `ready` may
    // update the pass's wait kind.
    unsafe {
        let ready = (*pass).wait.ready;
        let context = (*pass).wait.context;
        match ready {
            None => 1,
            Some(f) => f(context),
        }
    }
}

/// Returns the active wait kind, or `PASS_WAIT_OTHER` when waiting for nothing.
///
/// # Safety
/// `pass` must point to a live `Pass`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_waiting_for(pass: *const Pass) -> c_int {
    // SAFETY: Caller supplies a live `Pass`.
    unsafe {
        if (*pass).wait.ready.is_some() {
            (*pass).wait.kind
        } else {
            PASS_WAIT_OTHER
        }
    }
}

/// Returns non-zero when `pass` waits on a condition that has a notify callback.
///
/// # Safety
/// `pass` must point to a live `Pass`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_has_notify(pass: *const Pass) -> c_int {
    // SAFETY: Caller supplies a live `Pass`.
    unsafe { c_int::from((*pass).wait.ready.is_some() && (*pass).wait.notify.is_some()) }
}

/// Updates the wait kind of `pass` until its current wait ends.
///
/// # Safety
/// `pass` must point to a live `Pass`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_set_wait_kind(pass: *mut Pass, kind: c_int) {
    // SAFETY: Caller supplies a live `Pass`.
    unsafe {
        (*pass).wait.kind = kind;
    }
}

/// Blocks until `pass`'s current wait condition ends.
///
/// # Safety
/// `pass` must point to a live `Pass`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_block(pass: *const Pass) {
    // SAFETY: Copies callback and context before invoking the wait callback.
    unsafe {
        let block = (*pass).wait.block;
        let context = (*pass).wait.context;
        if let Some(f) = block {
            f(context);
        }
    }
}

/// Runs `pass` to completion, blocking at every yield.
///
/// # Safety
/// `pass` must point to a live, unfinished `Pass` on the single engine thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_run(pass: *mut Pass) {
    // SAFETY: Caller supplies a live, unfinished `Pass`.
    unsafe {
        while pass_resume(pass) == 0 {
            pass_block(pass);
        }
    }
}

/// Waits until one of the `n` passes is ready or `event` is signaled.
///
/// Returns `0` immediately when no pass is ready and none waits for the GPU or
/// carries a notify callback.
///
/// # Safety
/// When `n > 0`, `passes` must point to `n` live `Pass` pointers. `event` must
/// point to a live `ThreadsEvent` whenever polling or waiting on notifications.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_wait_for_any(
    passes: *const *mut Pass,
    n: c_int,
    event: *mut ThreadsEvent,
) -> c_int {
    let count = if n > 0 { n as usize } else { 0 };
    // SAFETY: Caller guarantees valid `passes` entries and live `event`.
    unsafe {
        loop {
            let mut gpu = false;
            let mut unnotified_gpu = false;
            let mut notified = false;
            for k in 0..count {
                let pass = *passes.add(k);
                if pass_ready(pass) != 0 {
                    return 1;
                }
                let is_gpu = pass_waiting_for(pass) == PASS_WAIT_GPU;
                let has_notify = (*pass).wait.notify.is_some();
                gpu |= is_gpu;
                unnotified_gpu |= is_gpu && !has_notify;
                notified |= has_notify;
            }
            if gpu && count == 1 {
                pass_block(*passes);
                return 1;
            }
            if unnotified_gpu {
                if threads_event_take(event) != 0 {
                    return 1;
                }
                cpu_yield_hint();
                continue;
            }
            if !notified {
                return 0;
            }
            for k in 0..count {
                let pass = *passes.add(k);
                let notify = (*pass).wait.notify;
                let context = (*pass).wait.context;
                if let Some(f) = notify {
                    f(context, event);
                }
            }
            threads_event_wait(event);
            return 1;
        }
    }
}

/// Returns the currently executing pass, or null when called outside a resume.
#[unsafe(no_mangle)]
pub extern "C" fn pass_current() -> *mut Pass {
    current_running()
}

/// Yields the active pass until `wait` finishes, unless it is already ready.
///
/// # Safety
/// Must be called inside a running pass with `wait` pointing to a valid `PassWait`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_wait(wait: *const PassWait) {
    // SAFETY: Single-threaded cooperative yield using raw pointers across `context_switch`.
    unsafe {
        let pass = current_running();
        if pass.is_null() {
            die_msg("pass_wait outside a pass");
        }
        let ready = (*wait).ready;
        let context = (*wait).context;
        if let Some(f) = ready
            && f(context) != 0
        {
            return;
        }
        if let Some(before) = ptr::read(&raw const pass_before_yield) {
            before();
        }
        (*pass).wait = *wait;
        context_switch(&raw mut (*pass).sp, current_resumer_sp());
    }
}

/// Waits for `group`, yielding with `PASS_WAIT_READ` when called inside a pass.
///
/// # Safety
/// `group` must point to a live `ThreadsGroup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_wait_group(group: *mut ThreadsGroup) {
    let ctx = group.cast::<c_void>();
    // SAFETY: Caller supplies a live task group.
    unsafe {
        if !current_running().is_null() {
            let wait = PassWait {
                ready: Some(group_ready),
                block: Some(group_block),
                context: ctx,
                kind: PASS_WAIT_READ,
                notify: Some(group_notify),
            };
            pass_wait(&raw const wait);
        } else {
            group_block(ctx);
        }
    }
}

/// Waits for `group`, yielding with `PASS_WAIT_OTHER` when called inside a pass.
///
/// # Safety
/// `group` must point to a live `ThreadsGroup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pass_wait_background(group: *mut ThreadsGroup) {
    let ctx = group.cast::<c_void>();
    // SAFETY: Caller supplies a live task group.
    unsafe {
        if !current_running().is_null() {
            let wait = PassWait {
                ready: Some(group_ready),
                block: Some(group_block),
                context: ctx,
                kind: PASS_WAIT_OTHER,
                notify: Some(group_notify),
            };
            pass_wait(&raw const wait);
        } else {
            group_block(ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::hint::black_box;
    use core::sync::atomic::{AtomicI32, Ordering};
    use std::sync::Mutex;

    use crate::platform::threads::{threads_event_free, threads_event_new};

    /// Serializes pass tests because the engine pass scheduler uses process globals.
    static PASS_TEST_LOCK: Mutex<()> = Mutex::new(());
    /// Accumulated sum of worker identifiers across yields.
    static COUNTER: AtomicI32 = AtomicI32::new(0);
    /// Shared variable isolated per pass using `pass_set_variables`.
    static mut SHARED: c_int = 0;
    /// Count of variable-swap resume callbacks observed.
    static RESUME_CALLBACKS: AtomicI32 = AtomicI32::new(0);
    /// Count of pre-yield hooks observed.
    static BEFORE_YIELD_CALLS: AtomicI32 = AtomicI32::new(0);

    /// Default per-pass stack size used by unit tests (1 MiB).
    const TEST_STACK_BYTES: usize = 1 << 20;
    /// Large stack size used by the deep recursion test (16 MiB).
    const DEEP_STACK_BYTES: usize = 16 << 20;
    /// Recursion depth exercising roughly 6 MiB of stack space.
    const DEEP_DEPTH: i32 = 100;
    /// Stack frame block size per recursive call (64 KiB).
    const DEEP_BLOCK_BYTES: usize = 64 * 1024;
    /// Maximum looks before a lone GPU wait ends without blocking.
    const LOOKS_UNTIL_OVER: c_int = 1000;
    /// Yield-resume iterations checked in the tight-loop test.
    const SWITCHES: usize = 200_000;
    /// macOS `QOS_CLASS_USER_INITIATED` priority value for test background work.
    #[cfg(not(threads_pthread))]
    const QOS_CLASS_USER_INITIATED: isize = 25;

    #[cfg(not(threads_pthread))]
    unsafe extern "C" {
        fn dispatch_group_create() -> *mut c_void;
        fn dispatch_release(obj: *mut c_void);
        fn dispatch_group_enter(group: *mut c_void);
        fn dispatch_group_leave(group: *mut c_void);
        fn dispatch_async_f(
            queue: *mut c_void,
            context: *mut c_void,
            work: unsafe extern "C" fn(*mut c_void),
        );
    }

    #[cfg(threads_pthread)]
    #[allow(improper_ctypes)]
    unsafe extern "C" {
        fn threads_group_new() -> *mut ThreadsGroup;
        fn threads_group_free(group: *mut ThreadsGroup);
        fn threads_group_enter(group: *mut ThreadsGroup);
        fn threads_group_leave(group: *mut ThreadsGroup);
        fn threads_async(
            group: *mut ThreadsGroup,
            priority: crate::platform::threads::ThreadsPriority,
            context: *mut c_void,
            func: extern "C" fn(*mut c_void),
        );
    }

    /// Creates a task group using the active threading backend.
    unsafe fn test_group_new() -> *mut ThreadsGroup {
        #[cfg(not(threads_pthread))]
        // SAFETY: Creates a retained GCD group cast to opaque `ThreadsGroup`.
        unsafe {
            dispatch_group_create().cast::<ThreadsGroup>()
        }
        #[cfg(threads_pthread)]
        // SAFETY: Allocates a pthread pool group.
        unsafe {
            threads_group_new()
        }
    }

    /// Frees a task group created for a test.
    unsafe fn test_group_free(group: *mut ThreadsGroup) {
        #[cfg(not(threads_pthread))]
        // SAFETY: Releases the retained GCD group.
        unsafe {
            dispatch_release(group.cast::<c_void>());
        }
        #[cfg(threads_pthread)]
        // SAFETY: Frees the pthread pool group.
        unsafe {
            threads_group_free(group);
        }
    }

    /// Increments a test task group's pending count.
    unsafe fn test_group_enter(group: *mut ThreadsGroup) {
        #[cfg(not(threads_pthread))]
        // SAFETY: Valid GCD group.
        unsafe {
            dispatch_group_enter(group.cast::<c_void>());
        }
        #[cfg(threads_pthread)]
        // SAFETY: Valid pthread pool group.
        unsafe {
            threads_group_enter(group);
        }
    }

    /// Decrements a test task group's pending count.
    unsafe extern "C" fn leave_group(group: *mut c_void) {
        #[cfg(not(threads_pthread))]
        // SAFETY: Valid GCD group with count >= 1.
        unsafe {
            dispatch_group_leave(group);
        }
        #[cfg(threads_pthread)]
        // SAFETY: Valid pthread pool group with count >= 1.
        unsafe {
            threads_group_leave(group.cast::<ThreadsGroup>());
        }
    }

    /// Runs `func(context)` asynchronously on the initiated priority pool.
    unsafe fn test_async(context: *mut c_void, func: unsafe extern "C" fn(*mut c_void)) {
        #[cfg(not(threads_pthread))]
        // SAFETY: Valid global GCD queue and callback payload.
        unsafe {
            let queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_async_f(queue, context, func);
        }
        #[cfg(threads_pthread)]
        // SAFETY: Valid pthread pool callback payload.
        unsafe {
            threads_async(
                ptr::null_mut(),
                crate::platform::threads::ThreadsPriority::Initiated,
                context,
                core::mem::transmute::<unsafe extern "C" fn(*mut c_void), extern "C" fn(*mut c_void)>(
                    func,
                ),
            );
        }
    }

    /// Predicate that always reports ready.
    unsafe extern "C" fn always_ready(_ctx: *mut c_void) -> c_int {
        1
    }

    /// Predicate that never reports ready.
    unsafe extern "C" fn never_ready(_ctx: *mut c_void) -> c_int {
        0
    }

    /// Predicate reading an integer flag pointed to by `flag`.
    unsafe extern "C" fn flag_ready(flag: *mut c_void) -> c_int {
        // SAFETY: Caller passes a valid pointer to `c_int`.
        unsafe { *flag.cast::<c_int>() }
    }

    /// Blocking callback setting the integer flag pointed to by `flag` to `1`.
    unsafe extern "C" fn flag_block(flag: *mut c_void) {
        // SAFETY: Caller passes a valid writable pointer to `c_int`.
        unsafe {
            *flag.cast::<c_int>() = 1;
        }
    }

    /// Arguments for the interleaving worker pass.
    struct WorkerArgs {
        /// Worker identifier appended to `log` and added to `COUNTER`.
        id: c_int,
        /// Number of yields to perform.
        yields: c_int,
        /// Ready flag flipped by `flag_block`.
        flag: c_int,
        /// Shared trace buffer recording worker order.
        log: *mut Vec<u8>,
    }

    /// Yields `yields` times while verifying a callee-saved floating-point value survives.
    unsafe extern "C" fn worker(argument: *mut c_void) {
        // SAFETY: `argument` remains live on the test stack until both passes finish.
        unsafe {
            let args = argument.cast::<WorkerArgs>();
            let expected = f64::from((*args).id) * 1.5;
            let kept = black_box(expected);
            for _ in 0..(*args).yields {
                (*args).flag = 0;
                let wait = PassWait {
                    ready: Some(flag_ready),
                    block: Some(flag_block),
                    context: (&raw mut (*args).flag).cast::<c_void>(),
                    ..PassWait::default()
                };
                pass_wait(&raw const wait);
                (*(*args).log).push(b'0' + (*args).id as u8);
                COUNTER.fetch_add((*args).id, Ordering::Relaxed);
            }
            assert_eq!(kept.to_bits(), expected.to_bits());
        }
    }

    /// Performs a wait that is already ready and checks that it does not yield.
    unsafe extern "C" fn waits_for_nothing(argument: *mut c_void) {
        // SAFETY: `argument` points to a valid `c_int` on the caller stack.
        unsafe {
            let self_pass = pass_current();
            let wait = PassWait {
                ready: Some(always_ready),
                ..PassWait::default()
            };
            pass_wait(&raw const wait);
            assert_eq!(pass_current(), self_pass);
            *argument.cast::<c_int>() = 1;
        }
    }

    /// Recurses `depth` frames, touching a 64 KiB buffer per frame.
    #[inline(never)]
    fn deep(depth: i32) -> i32 {
        let mut block = [0u8; DEEP_BLOCK_BYTES];
        // SAFETY: `block[0]` is a valid aligned byte in this frame.
        unsafe {
            ptr::write_volatile(block.as_mut_ptr(), depth as u8);
            let value = i32::from(ptr::read_volatile(block.as_ptr()));
            if depth > 0 {
                deep(depth - 1) + value
            } else {
                value
            }
        }
    }

    /// Pass body invoking `deep(DEEP_DEPTH)`.
    unsafe extern "C" fn deep_body(argument: *mut c_void) {
        // SAFETY: `argument` points to a writable `i32`.
        unsafe {
            *argument.cast::<i32>() = deep(DEEP_DEPTH);
        }
    }

    /// Pass body checking isolated ownership of `SHARED` across a yield.
    unsafe extern "C" fn uses_variable(argument: *mut c_void) {
        // SAFETY: `argument` points to a valid `c_int`; `SHARED` is swapped by the scheduler.
        unsafe {
            let value = *argument.cast::<c_int>();
            let initial = ptr::read(&raw const SHARED);
            assert_eq!(initial, 0);
            SHARED = value;
            let mut flag: c_int = 0;
            let wait = PassWait {
                ready: Some(flag_ready),
                block: Some(flag_block),
                context: (&raw mut flag).cast::<c_void>(),
                ..PassWait::default()
            };
            pass_wait(&raw const wait);
            let after = ptr::read(&raw const SHARED);
            assert_eq!(after, value);
        }
    }

    /// Records each variable-swap callback invocation.
    unsafe extern "C" fn count_resume_callback() {
        RESUME_CALLBACKS.fetch_add(1, Ordering::Relaxed);
    }

    /// Records each pre-yield hook invocation.
    unsafe extern "C" fn count_before_yield() {
        BEFORE_YIELD_CALLS.fetch_add(1, Ordering::Relaxed);
    }

    /// Async callback signaling the passed `ThreadsEvent`.
    unsafe extern "C" fn signal_event_async(event: *mut c_void) {
        // SAFETY: Event stays live until the test joins it.
        unsafe {
            threads_event_signal(event.cast::<ThreadsEvent>());
        }
    }

    /// Pass body waiting on a read task group.
    unsafe extern "C" fn waits_for_group(group: *mut c_void) {
        // SAFETY: Caller passes a live `ThreadsGroup`.
        unsafe {
            pass_wait_group(group.cast::<ThreadsGroup>());
        }
    }

    /// Pass body waiting on an off-GPU background task group.
    unsafe extern "C" fn waits_for_background(group: *mut c_void) {
        // SAFETY: Caller passes a live `ThreadsGroup`.
        unsafe {
            pass_wait_background(group.cast::<ThreadsGroup>());
        }
    }

    /// Predicate turning ready on its third check.
    unsafe extern "C" fn third_look(looks: *mut c_void) -> c_int {
        // SAFETY: Caller passes a writable `c_int`.
        unsafe {
            let p = looks.cast::<c_int>();
            *p += 1;
            c_int::from(*p >= 3)
        }
    }

    /// Pass body waiting on an unnotified GPU condition.
    unsafe extern "C" fn waits_for_gpu(looks: *mut c_void) {
        let wait = PassWait {
            ready: Some(third_look),
            context: looks,
            kind: PASS_WAIT_GPU,
            ..PassWait::default()
        };
        // SAFETY: Runs inside a pass with valid stack `wait`.
        unsafe {
            pass_wait(&raw const wait);
        }
    }

    /// State for a lone GPU wait whose `block` callback resolves it.
    struct LoneGpuWait {
        /// Number of `ready` polls performed.
        looks: c_int,
        /// Set to `1` when `block` runs.
        blocked: c_int,
    }

    /// Predicate ending only once blocked or polled more than `LOOKS_UNTIL_OVER` times.
    unsafe extern "C" fn lone_gpu_wait_over(wait: *mut c_void) -> c_int {
        // SAFETY: Caller passes a live `LoneGpuWait`.
        unsafe {
            let state = wait.cast::<LoneGpuWait>();
            if (*state).blocked != 0 {
                return 1;
            }
            (*state).looks += 1;
            c_int::from((*state).looks > LOOKS_UNTIL_OVER)
        }
    }

    /// Marks the lone GPU wait as blocked and complete.
    unsafe extern "C" fn block_lone_gpu_wait(wait: *mut c_void) {
        // SAFETY: Caller passes a live `LoneGpuWait`.
        unsafe {
            (*wait.cast::<LoneGpuWait>()).blocked = 1;
        }
    }

    /// Pass body entering a lone GPU wait.
    unsafe extern "C" fn waits_for_gpu_alone(wait: *mut c_void) {
        let spec = PassWait {
            ready: Some(lone_gpu_wait_over),
            block: Some(block_lone_gpu_wait),
            context: wait,
            kind: PASS_WAIT_GPU,
            notify: None,
        };
        // SAFETY: Runs inside a pass with valid stack `spec`.
        unsafe {
            pass_wait(&raw const spec);
        }
    }

    /// State for a notified GPU wait resolved asynchronously.
    struct NotifiedGpuWait {
        /// Non-zero once the background callback finishes.
        done: AtomicI32,
        /// Number of times `notify` ran.
        notified: c_int,
        /// Target event signaled by the background callback.
        target: *mut ThreadsEvent,
    }

    /// Predicate checking `NotifiedGpuWait::done`.
    unsafe extern "C" fn notified_gpu_ready(wait: *mut c_void) -> c_int {
        // SAFETY: Caller passes a live `NotifiedGpuWait`.
        unsafe {
            (*wait.cast::<NotifiedGpuWait>())
                .done
                .load(Ordering::Acquire)
        }
    }

    /// Background callback completing a `NotifiedGpuWait` and signaling its event.
    unsafe extern "C" fn finish_notified_gpu(wait: *mut c_void) {
        // SAFETY: `wait` stays live until the test finishes resuming the pass.
        unsafe {
            let state = wait.cast::<NotifiedGpuWait>();
            (*state).done.store(1, Ordering::Release);
            threads_event_signal((*state).target);
        }
    }

    /// Notify callback scheduling asynchronous completion of `NotifiedGpuWait`.
    unsafe extern "C" fn notified_gpu_notify(wait: *mut c_void, target: *mut ThreadsEvent) {
        // SAFETY: `wait` and `target` stay live until `pass_wait_for_any` returns.
        unsafe {
            let state = wait.cast::<NotifiedGpuWait>();
            (*state).notified += 1;
            (*state).target = target;
            test_async(wait, finish_notified_gpu);
        }
    }

    /// Pass body entering a notified GPU wait.
    unsafe extern "C" fn waits_for_notified_gpu(wait: *mut c_void) {
        let spec = PassWait {
            ready: Some(notified_gpu_ready),
            block: None,
            context: wait,
            kind: PASS_WAIT_GPU,
            notify: Some(notified_gpu_notify),
        };
        // SAFETY: Runs inside a pass with valid stack `spec`.
        unsafe {
            pass_wait(&raw const spec);
        }
    }

    /// Pass body waiting indefinitely without GPU or notify semantics.
    unsafe extern "C" fn waits_for_another_pass(_ctx: *mut c_void) {
        let spec = PassWait {
            ready: Some(never_ready),
            kind: PASS_WAIT_OTHER,
            ..PassWait::default()
        };
        // SAFETY: Runs inside a pass with valid stack `spec`.
        unsafe {
            pass_wait(&raw const spec);
        }
    }

    /// Pass body performing `SWITCHES` consecutive yields.
    unsafe extern "C" fn yielding_loop(_ctx: *mut c_void) {
        for _ in 0..SWITCHES {
            let mut flag: c_int = 0;
            let spec = PassWait {
                ready: Some(flag_ready),
                context: (&raw mut flag).cast::<c_void>(),
                ..PassWait::default()
            };
            // SAFETY: Runs inside a pass with valid stack `spec`.
            unsafe {
                pass_wait(&raw const spec);
            }
        }
    }

    #[test]
    fn passes_interleave_preserve_fp_and_handle_ready_wait() {
        let _guard = PASS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        COUNTER.store(0, Ordering::Relaxed);
        let mut log = Vec::new();
        let mut a = WorkerArgs {
            id: 1,
            yields: 3,
            flag: 0,
            log: &raw mut log,
        };
        let mut b = WorkerArgs {
            id: 2,
            yields: 3,
            flag: 0,
            log: &raw mut log,
        };
        // SAFETY: Both `WorkerArgs` outlive `pass_free`.
        unsafe {
            let p = pass_new(worker, (&raw mut a).cast::<c_void>(), TEST_STACK_BYTES);
            let q = pass_new(worker, (&raw mut b).cast::<c_void>(), TEST_STACK_BYTES);
            assert!(pass_current().is_null());
            let mut ends = 0;
            for _ in 0..4 {
                ends += pass_resume(p);
                pass_block(p);
                ends += pass_resume(q);
                pass_block(q);
            }
            assert_eq!(log.as_slice(), b"121212");
            assert_eq!(COUNTER.load(Ordering::Relaxed), 9);
            assert_eq!(ends, 2);
            pass_free(p);
            pass_free(q);

            let mut done: c_int = 0;
            let immediate = pass_new(
                waits_for_nothing,
                (&raw mut done).cast::<c_void>(),
                TEST_STACK_BYTES,
            );
            assert_eq!(pass_resume(immediate), 1);
            assert_eq!(done, 1);
            pass_free(immediate);
        }
    }

    #[test]
    fn pass_handles_deep_stack_recursion() {
        let _guard = PASS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut result: i32 = -1;
        // SAFETY: `result` outlives `pass_run` and `pass_free`.
        unsafe {
            let p = pass_new(
                deep_body,
                (&raw mut result).cast::<c_void>(),
                DEEP_STACK_BYTES,
            );
            pass_run(p);
            pass_free(p);
        }
        assert_eq!(result, DEEP_DEPTH * (DEEP_DEPTH + 1) / 2);
    }

    #[test]
    fn pass_swaps_variables_and_runs_hooks() {
        let _guard = PASS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        RESUME_CALLBACKS.store(0, Ordering::Relaxed);
        BEFORE_YIELD_CALLS.store(0, Ordering::Relaxed);
        let mut one: c_int = 11;
        let mut two: c_int = 22;
        let variables = [PassVariable {
            address: (&raw mut SHARED).cast::<c_void>(),
            bytes: core::mem::size_of::<c_int>(),
        }];
        // SAFETY: Serialized by `PASS_TEST_LOCK`; `SHARED` and arguments outlive both passes.
        unsafe {
            SHARED = 0;
            pass_before_yield = Some(count_before_yield);
            let p = pass_new(
                uses_variable,
                (&raw mut one).cast::<c_void>(),
                TEST_STACK_BYTES,
            );
            let q = pass_new(
                uses_variable,
                (&raw mut two).cast::<c_void>(),
                TEST_STACK_BYTES,
            );
            pass_set_variables(p, variables.as_ptr(), 1);
            pass_set_variables(q, variables.as_ptr(), 1);
            pass_set_resume_callback(p, Some(count_resume_callback));
            assert_eq!(pass_resume(p), 0);
            assert_eq!(pass_resume(q), 0);
            pass_block(p);
            pass_block(q);
            assert_eq!(pass_resume(p), 1);
            assert_eq!(pass_resume(q), 1);
            let restored = ptr::read(&raw const SHARED);
            assert_eq!(restored, 0);
            assert_eq!(RESUME_CALLBACKS.load(Ordering::Relaxed), 4);
            assert_eq!(BEFORE_YIELD_CALLS.load(Ordering::Relaxed), 2);
            pass_before_yield = None;
            pass_free(p);
            pass_free(q);
        }
    }

    #[test]
    fn pass_waits_for_groups_events_and_gpu_conditions() {
        let _guard = PASS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `PASS_TEST_LOCK`; all stack state outlives every pass and async task.
        unsafe {
            let group = test_group_new();
            test_group_enter(group);
            let p = pass_new(waits_for_group, group.cast::<c_void>(), TEST_STACK_BYTES);
            assert_eq!(pass_resume(p), 0);
            assert_eq!(pass_ready(p), 0);
            assert_eq!(pass_waiting_for(p), PASS_WAIT_READ);
            assert_eq!(pass_has_notify(p), 1);
            pass_set_wait_kind(p, PASS_WAIT_OTHER);
            assert_eq!(pass_waiting_for(p), PASS_WAIT_OTHER);
            test_async(group.cast::<c_void>(), leave_group);
            pass_block(p);
            assert_ne!(pass_ready(p), 0);
            assert_eq!(pass_resume(p), 1);
            pass_free(p);

            test_group_enter(group);
            let bg = pass_new(
                waits_for_background,
                group.cast::<c_void>(),
                TEST_STACK_BYTES,
            );
            assert_eq!(pass_resume(bg), 0);
            assert_eq!(pass_waiting_for(bg), PASS_WAIT_OTHER);
            leave_group(group.cast::<c_void>());
            assert_eq!(pass_resume(bg), 1);
            pass_free(bg);

            let event = threads_event_new();
            test_group_enter(group);
            let p = pass_new(waits_for_group, group.cast::<c_void>(), TEST_STACK_BYTES);
            pass_resume(p);
            test_async(group.cast::<c_void>(), leave_group);
            assert_eq!(pass_wait_for_any(&raw const p, 1, event), 1);
            assert_ne!(pass_ready(p), 0);
            assert_eq!(pass_resume(p), 1);
            pass_free(p);

            test_group_enter(group);
            let p = pass_new(waits_for_group, group.cast::<c_void>(), TEST_STACK_BYTES);
            pass_resume(p);
            test_async(event.cast::<c_void>(), signal_event_async);
            assert_eq!(pass_wait_for_any(&raw const p, 1, event), 1);
            assert_eq!(pass_ready(p), 0);
            leave_group(group.cast::<c_void>());
            threads_event_wait(event);
            pass_block(p);
            assert_eq!(pass_resume(p), 1);
            pass_free(p);
            test_group_free(group);

            let mut looks: c_int = 0;
            let pair = [
                pass_new(
                    waits_for_gpu,
                    (&raw mut looks).cast::<c_void>(),
                    TEST_STACK_BYTES,
                ),
                pass_new(waits_for_another_pass, ptr::null_mut(), TEST_STACK_BYTES),
            ];
            pass_resume(pair[0]);
            pass_resume(pair[1]);
            assert_eq!(pass_has_notify(pair[0]), 0);
            assert_eq!(pass_wait_for_any(pair.as_ptr(), 2, event), 1);
            assert_eq!(looks, 3);
            assert_ne!(pass_ready(pair[0]), 0);
            assert_eq!(pass_resume(pair[0]), 1);
            assert_eq!(pass_wait_for_any(pair.as_ptr().add(1), 1, event), 0);
            pass_free(pair[0]);
            pass_free(pair[1]);

            let mut alone = LoneGpuWait {
                looks: 0,
                blocked: 0,
            };
            let lone = pass_new(
                waits_for_gpu_alone,
                (&raw mut alone).cast::<c_void>(),
                TEST_STACK_BYTES,
            );
            pass_resume(lone);
            assert_eq!(pass_wait_for_any(&raw const lone, 1, event), 1);
            assert_eq!(alone.blocked, 1);
            assert_eq!(pass_resume(lone), 1);
            pass_free(lone);

            let mut ng = NotifiedGpuWait {
                done: AtomicI32::new(0),
                notified: 0,
                target: ptr::null_mut(),
            };
            let npair = [
                pass_new(
                    waits_for_notified_gpu,
                    (&raw mut ng).cast::<c_void>(),
                    TEST_STACK_BYTES,
                ),
                pass_new(waits_for_another_pass, ptr::null_mut(), TEST_STACK_BYTES),
            ];
            pass_resume(npair[0]);
            pass_resume(npair[1]);
            assert_eq!(pass_has_notify(npair[0]), 1);
            assert_eq!(pass_wait_for_any(npair.as_ptr(), 2, event), 1);
            assert_eq!(ng.notified, 1);
            assert_ne!(pass_ready(npair[0]), 0);
            assert_eq!(pass_resume(npair[0]), 1);
            pass_free(npair[0]);
            pass_free(npair[1]);
            threads_event_free(event);
        }
    }

    #[test]
    fn pass_handles_repeated_yield_and_resume() {
        let _guard = PASS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Runs on the current thread while `PASS_TEST_LOCK` is held.
        unsafe {
            let p = pass_new(yielding_loop, ptr::null_mut(), TEST_STACK_BYTES);
            let mut count = 0usize;
            while pass_resume(p) == 0 {
                count += 1;
            }
            assert_eq!(count, SWITCHES);
            pass_free(p);
        }
    }

    #[test]
    fn pass_wait_outside_pass_terminates_process() {
        const ENV_KEY: &str = "EREMITE_TEST_PASS_WAIT_OUTSIDE";
        if std::env::var_os(ENV_KEY).is_some() {
            let wait = PassWait::default();
            // SAFETY: Intentionally triggers fatal error in an isolated child process.
            unsafe {
                pass_wait(&raw const wait);
            }
            return;
        }
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "engine::pass::tests::pass_wait_outside_pass_terminates_process",
            ])
            .env(ENV_KEY, "1")
            .output()
            .expect("spawn child test");
        assert_eq!(output.status.code(), Some(1));
    }
}
