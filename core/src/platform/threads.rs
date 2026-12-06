//! Background task dispatch, parallel loops, task groups, and one-shot events.
//!
//! Uses Grand Central Dispatch by default on macOS, or an on-demand POSIX
//! thread pool when built with `EREMITE_THREADS=pthread` (`cfg(threads_pthread)`).

use core::ffi::{c_int, c_uint, c_void};
#[cfg(not(threads_pthread))]
use core::ptr;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};

/// macOS `QOS_CLASS_USER_INTERACTIVE` priority value.
const QOS_CLASS_USER_INTERACTIVE: c_uint = 33;
/// macOS `QOS_CLASS_USER_INITIATED` priority value.
const QOS_CLASS_USER_INITIATED: c_uint = 25;

/// Scheduling priority class matching `ThreadsPriority` in C headers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThreadsPriority {
    /// Latency-sensitive work waited on by an active decoding token.
    Interactive = 0,
    /// Throughput work waited on by prompt evaluation or weight loading.
    Initiated = 1,
}

impl ThreadsPriority {
    /// Maps this priority to its macOS pthread / GCD QoS class.
    const fn qos_class(self) -> c_uint {
        match self {
            Self::Interactive => QOS_CLASS_USER_INTERACTIVE,
            Self::Initiated => QOS_CLASS_USER_INITIATED,
        }
    }
}

/// Latching binary event matching `ThreadsEvent`: multiple signals coalesce to
/// one, and `wait` / `take` consume the pending signal.
pub struct ThreadsEvent {
    /// Lock-free mirror of the pending flag for fast non-blocking polls.
    pending: AtomicBool,
    /// Pending signal state guarded by the mutex for blocking waits.
    signaled: Mutex<bool>,
    /// Condition variable woken whenever `signaled` turns true.
    changed: Condvar,
}

impl ThreadsEvent {
    /// Creates a new unsignaled event.
    pub const fn new() -> Self {
        Self {
            pending: AtomicBool::new(false),
            signaled: Mutex::new(false),
            changed: Condvar::new(),
        }
    }

    /// Marks the event signaled and wakes one waiter.
    pub fn signal(&self) {
        let mut flag = self.signaled.lock().unwrap_or_else(|e| e.into_inner());
        *flag = true;
        self.pending.store(true, Ordering::Release);
        self.changed.notify_one();
    }

    /// Blocks until the event is signaled, then clears the signal.
    pub fn wait(&self) {
        let mut flag = self.signaled.lock().unwrap_or_else(|e| e.into_inner());
        while !*flag {
            flag = self.changed.wait(flag).unwrap_or_else(|e| e.into_inner());
        }
        *flag = false;
        self.pending.store(false, Ordering::Release);
    }

    /// Consumes a pending signal without blocking, returning whether one existed.
    pub fn take(&self) -> bool {
        if !self.pending.load(Ordering::Acquire) {
            return false;
        }
        let mut flag = self.signaled.lock().unwrap_or_else(|e| e.into_inner());
        let was = *flag;
        *flag = false;
        self.pending.store(false, Ordering::Release);
        was
    }
}

impl Default for ThreadsEvent {
    fn default() -> Self {
        Self::new()
    }
}

unsafe extern "C" {
    fn pthread_attr_set_qos_class_np(
        attr: *mut libc::pthread_attr_t,
        qos_class: c_uint,
        relative_priority: c_int,
    ) -> c_int;
    fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) -> c_int;
}

/// Sets the calling thread's macOS QoS priority class.
pub fn set_current_priority(priority: ThreadsPriority) {
    // SAFETY: Standard macOS pthread QoS setter for the current thread.
    unsafe {
        let _ = pthread_set_qos_class_self_np(priority.qos_class(), 0);
    }
}

/// Spawns a detached OS thread running `fn_ptr(context)` at `priority`.
///
/// # Safety
/// `fn_ptr` and `context` must be safe to run concurrently on a detached thread.
pub unsafe extern "C" fn threads_spawn(
    priority: ThreadsPriority,
    fn_ptr: extern "C" fn(*mut c_void) -> *mut c_void,
    context: *mut c_void,
) {
    // SAFETY: Initializes, configures, uses, and destroys a stack `pthread_attr_t`.
    unsafe {
        let mut attrs: libc::pthread_attr_t = core::mem::zeroed();
        libc::pthread_attr_init(&raw mut attrs);
        libc::pthread_attr_setdetachstate(&raw mut attrs, libc::PTHREAD_CREATE_DETACHED);
        let _ = pthread_attr_set_qos_class_np(&raw mut attrs, priority.qos_class(), 0);
        let mut thread: libc::pthread_t = core::mem::zeroed();
        let rc = libc::pthread_create(&raw mut thread, &raw const attrs, fn_ptr, context);
        libc::pthread_attr_destroy(&raw mut attrs);
        if rc != 0 {
            eprintln!("threads: cannot create a thread");
            std::process::abort();
        }
    }
}

/// Sets the calling thread's scheduling priority (C-ABI `threads_set_priority`).
pub extern "C" fn threads_set_priority(priority: ThreadsPriority) {
    set_current_priority(priority);
}

/// Allocates a new unsignaled [`ThreadsEvent`] (C-ABI `threads_event_new`).
pub extern "C" fn threads_event_new() -> *mut ThreadsEvent {
    Box::into_raw(Box::new(ThreadsEvent::new()))
}

/// Frees a [`ThreadsEvent`] created by [`threads_event_new`].
///
/// # Safety
/// `event` must be null or a live pointer returned by [`threads_event_new`]
/// with no remaining pending notifications or waiters.
pub unsafe extern "C" fn threads_event_free(event: *mut ThreadsEvent) {
    if !event.is_null() {
        // SAFETY: Reclaims the box created in `threads_event_new`.
        unsafe { drop(Box::from_raw(event)) };
    }
}

/// Signals `event` and wakes one waiter (C-ABI `threads_event_signal`).
///
/// # Safety
/// `event` must point to a live [`ThreadsEvent`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn threads_event_signal(event: *mut ThreadsEvent) {
    // SAFETY: Caller provides a live `ThreadsEvent`.
    unsafe { (&*event).signal() };
}

/// Blocks until `event` is signaled and consumes the signal.
///
/// # Safety
/// `event` must point to a live [`ThreadsEvent`].
pub unsafe extern "C" fn threads_event_wait(event: *mut ThreadsEvent) {
    // SAFETY: Caller provides a live `ThreadsEvent`.
    unsafe { (&*event).wait() };
}

/// Consumes a pending signal on `event` without blocking.
///
/// # Safety
/// `event` must point to a live [`ThreadsEvent`].
pub unsafe extern "C" fn threads_event_take(event: *mut ThreadsEvent) -> c_int {
    // SAFETY: Caller provides a live `ThreadsEvent`.
    c_int::from(unsafe { (&*event).take() })
}

// ---- Optional POSIX thread-pool backend (`EREMITE_THREADS=pthread`) ----

/// Opaque task-group handle used under the Grand Central Dispatch backend.
#[cfg(not(threads_pthread))]
#[repr(C)]
pub struct ThreadsGroup {
    /// Prevents external construction outside dispatch APIs.
    _private: [u8; 0],
}

/// Opaque task-group type exported when the `pthread` backend is active.
#[cfg(threads_pthread)]
pub struct ThreadsGroup {
    /// Count and pending notification list protected by a mutex.
    inner: Mutex<GroupInner>,
    /// Condition variable broadcast when `count` hits zero.
    finished: Condvar,
}

#[cfg(threads_pthread)]
struct GroupInner {
    /// Number of active tasks in the group.
    count: isize,
    /// Distinct events to signal once `count` drops to zero.
    events: Vec<usize>,
}

#[cfg(threads_pthread)]
mod pthread_pool {
    use super::*;
    use core::ffi::c_char;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::collections::VecDeque;
    use std::sync::OnceLock;

    /// Maximum worker threads spawned per priority queue.
    const MAX_WORKERS: usize = 64;

    /// Queued C task entry.
    struct Task {
        /// Optional owning group address (`0` when ungrouped).
        group: usize,
        /// Opaque user context pointer.
        context: usize,
        /// Task callback function.
        func: extern "C" fn(*mut c_void),
    }

    /// Mutex-protected queue and worker counters for one priority level.
    struct PoolState {
        /// FIFO queue of pending tasks.
        queue: VecDeque<Task>,
        /// Total spawned workers in this pool.
        workers: usize,
        /// Workers currently blocked waiting for a task.
        idle: usize,
    }

    /// One priority pool.
    struct Pool {
        /// Mutable queue and counters.
        state: Mutex<PoolState>,
        /// Signaled whenever a task enters `queue`.
        ready: Condvar,
    }

    static POOLS: OnceLock<[Pool; 2]> = OnceLock::new();

    fn pool_for(priority: ThreadsPriority) -> &'static Pool {
        let pools = POOLS.get_or_init(|| {
            [
                Pool {
                    state: Mutex::new(PoolState {
                        queue: VecDeque::new(),
                        workers: 0,
                        idle: 0,
                    }),
                    ready: Condvar::new(),
                },
                Pool {
                    state: Mutex::new(PoolState {
                        queue: VecDeque::new(),
                        workers: 0,
                        idle: 0,
                    }),
                    ready: Condvar::new(),
                },
            ]
        });
        &pools[priority as usize]
    }

    extern "C" fn worker_main(arg: *mut c_void) -> *mut c_void {
        // SAFETY: `arg` points to a `'static` entry in `POOLS`.
        let pool = unsafe { &*arg.cast::<Pool>() };
        loop {
            let task = {
                let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(t) = st.queue.pop_front() {
                        break t;
                    }
                    st.idle += 1;
                    st = pool.ready.wait(st).unwrap_or_else(|e| e.into_inner());
                    st.idle -= 1;
                }
            };
            (task.func)(task.context as *mut c_void);
            if task.group != 0 {
                // SAFETY: Group stayed alive while its entered count was > 0.
                unsafe { threads_group_leave(task.group as *mut ThreadsGroup) };
            }
        }
    }

    /// Returns `"pthread"` as the active threads backend name.
    pub extern "C" fn threads_backend() -> *const c_char {
        c"pthread".as_ptr()
    }

    /// Creates a new empty [`ThreadsGroup`].
    pub extern "C" fn threads_group_new() -> *mut ThreadsGroup {
        Box::into_raw(Box::new(ThreadsGroup {
            inner: Mutex::new(GroupInner {
                count: 0,
                events: Vec::new(),
            }),
            finished: Condvar::new(),
        }))
    }

    /// Frees `group`.
    ///
    /// # Safety
    /// `group` must be a live pointer returned by [`threads_group_new`].
    pub unsafe extern "C" fn threads_group_free(group: *mut ThreadsGroup) {
        if !group.is_null() {
            // SAFETY: Reclaims the box created in `threads_group_new`.
            unsafe { drop(Box::from_raw(group)) };
        }
    }

    /// Increments `group`'s active task count.
    ///
    /// # Safety
    /// `group` must point to a live [`ThreadsGroup`].
    pub unsafe extern "C" fn threads_group_enter(group: *mut ThreadsGroup) {
        // SAFETY: Valid `ThreadsGroup`.
        let g = unsafe { &*group };
        g.inner.lock().unwrap_or_else(|e| e.into_inner()).count += 1;
    }

    /// Decrements `group`'s active task count, signaling waiters and events at zero.
    ///
    /// # Safety
    /// `group` must point to a live [`ThreadsGroup`] with count >= 1.
    pub unsafe extern "C" fn threads_group_leave(group: *mut ThreadsGroup) {
        // SAFETY: Valid `ThreadsGroup`.
        let g = unsafe { &*group };
        let to_signal = {
            let mut inner = g.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.count -= 1;
            if inner.count == 0 {
                g.finished.notify_all();
                core::mem::take(&mut inner.events)
            } else {
                Vec::new()
            }
        };
        for ev in to_signal {
            // SAFETY: Event remains live until signaled per C header contract.
            unsafe { threads_event_signal(ev as *mut ThreadsEvent) };
        }
    }

    /// Returns non-zero when `group`'s active count is zero.
    ///
    /// # Safety
    /// `group` must point to a live [`ThreadsGroup`].
    pub unsafe extern "C" fn threads_group_done(group: *mut ThreadsGroup) -> c_int {
        // SAFETY: Valid `ThreadsGroup`.
        let g = unsafe { &*group };
        c_int::from(g.inner.lock().unwrap_or_else(|e| e.into_inner()).count == 0)
    }

    /// Blocks until `group`'s active count reaches zero.
    ///
    /// # Safety
    /// `group` must point to a live [`ThreadsGroup`].
    pub unsafe extern "C" fn threads_group_wait(group: *mut ThreadsGroup) {
        // SAFETY: Valid `ThreadsGroup`.
        let g = unsafe { &*group };
        let mut inner = g.inner.lock().unwrap_or_else(|e| e.into_inner());
        while inner.count != 0 {
            inner = g.finished.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Signals `event` once `group`'s count reaches zero (or immediately if already zero).
    ///
    /// # Safety
    /// `group` and `event` must point to live objects.
    pub unsafe extern "C" fn threads_group_notify(
        group: *mut ThreadsGroup,
        event: *mut ThreadsEvent,
    ) {
        // SAFETY: Valid `ThreadsGroup` and `ThreadsEvent`.
        let g = unsafe { &*group };
        let immediate = {
            let mut inner = g.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.count == 0 {
                true
            } else {
                let addr = event as usize;
                if !inner.events.contains(&addr) {
                    inner.events.push(addr);
                }
                false
            }
        };
        if immediate {
            // SAFETY: Valid `ThreadsEvent`.
            unsafe { threads_event_signal(event) };
        }
    }

    /// Enqueues `func(context)` on the priority pool, optionally tracked by `group`.
    ///
    /// # Safety
    /// `group` must be null or live; `func(context)` must be safe to run asynchronously.
    pub unsafe extern "C" fn threads_async(
        group: *mut ThreadsGroup,
        priority: ThreadsPriority,
        context: *mut c_void,
        func: extern "C" fn(*mut c_void),
    ) {
        if !group.is_null() {
            // SAFETY: Valid `ThreadsGroup`.
            unsafe { threads_group_enter(group) };
        }
        let pool = pool_for(priority);
        let grow = {
            let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            st.queue.push_back(Task {
                group: group as usize,
                context: context as usize,
                func,
            });
            let need = st.queue.len() > st.idle && st.workers < MAX_WORKERS;
            if need {
                st.workers += 1;
            }
            pool.ready.notify_one();
            need
        };
        if grow {
            // SAFETY: `pool` is `'static`.
            unsafe {
                threads_spawn(
                    priority,
                    worker_main,
                    (pool as *const Pool).cast_mut().cast::<c_void>(),
                );
            }
        }
    }

    struct LoopState {
        next: AtomicUsize,
        count: usize,
        context: usize,
        func: extern "C" fn(*mut c_void, usize),
    }

    extern "C" fn run_loop(arg: *mut c_void) {
        // SAFETY: `arg` lives on `threads_apply`'s stack until `threads_group_wait` returns.
        let state = unsafe { &*arg.cast::<LoopState>() };
        loop {
            let idx = state.next.fetch_add(1, Ordering::Relaxed);
            if idx >= state.count {
                break;
            }
            (state.func)(state.context as *mut c_void, idx);
        }
    }

    /// Runs `func(context, i)` for `0..count` across available CPU cores and waits.
    ///
    /// # Safety
    /// `func(context, i)` must be safe to execute concurrently for distinct indices `i`.
    pub unsafe extern "C" fn threads_apply(
        count: usize,
        priority: ThreadsPriority,
        context: *mut c_void,
        func: extern "C" fn(*mut c_void, usize),
    ) {
        if count == 0 {
            return;
        }
        let state = LoopState {
            next: AtomicUsize::new(0),
            count,
            context: context as usize,
            func,
        };
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let helpers = cpus.saturating_sub(1).min(count - 1);
        let group = threads_group_new();
        let state_ptr = (&raw const state).cast_mut().cast::<c_void>();
        for _ in 0..helpers {
            // SAFETY: `state` outlives `threads_group_wait(group)`.
            unsafe { threads_async(group, priority, state_ptr, run_loop) };
        }
        run_loop(state_ptr);
        // SAFETY: Waits for all helpers then frees `group`.
        unsafe {
            threads_group_wait(group);
            threads_group_free(group);
        }
    }
}

#[cfg(threads_pthread)]
pub use pthread_pool::{
    threads_apply, threads_async, threads_backend, threads_group_done, threads_group_enter,
    threads_group_free, threads_group_leave, threads_group_new, threads_group_notify,
    threads_group_wait,
};

/// Safe Rust parallel-for helper using GCD on macOS by default.
pub fn parallel_for<F>(count: usize, priority: ThreadsPriority, body: F)
where
    F: Fn(usize) + Sync,
{
    if count == 0 {
        return;
    }
    if count == 1 {
        body(0);
        return;
    }
    #[cfg(not(threads_pthread))]
    {
        unsafe extern "C" {
            fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
            fn dispatch_apply_f(
                iterations: usize,
                queue: *mut c_void,
                context: *mut c_void,
                work: extern "C" fn(*mut c_void, usize),
            );
        }
        extern "C" fn trampoline<F: Fn(usize) + Sync>(ctx: *mut c_void, idx: usize) {
            // SAFETY: `ctx` points to `body` which stays alive for the duration of `dispatch_apply_f`.
            unsafe { (&*ctx.cast::<F>())(idx) };
        }
        // SAFETY: `dispatch_apply_f` runs synchronously and joins before returning.
        unsafe {
            let queue = dispatch_get_global_queue(priority.qos_class() as isize, 0);
            dispatch_apply_f(
                count,
                queue,
                (&raw const body).cast_mut().cast::<c_void>(),
                trampoline::<F>,
            );
        }
    }
    #[cfg(threads_pthread)]
    {
        extern "C" fn trampoline<F: Fn(usize) + Sync>(ctx: *mut c_void, idx: usize) {
            // SAFETY: `ctx` points to `body` which stays alive until `threads_apply` returns.
            unsafe { (&*ctx.cast::<F>())(idx) };
        }
        // SAFETY: `threads_apply` joins all helper threads before returning.
        unsafe {
            pthread_pool::threads_apply(
                count,
                priority,
                (&raw const body).cast_mut().cast::<c_void>(),
                trampoline::<F>,
            );
        }
    }
}

/// Safe RAII wrapper around a GCD dispatch group for Rust engine callers.
#[cfg(not(threads_pthread))]
pub struct ThreadGroup {
    /// Underlying retained `dispatch_group_t`.
    raw: *mut c_void,
}

#[cfg(not(threads_pthread))]
impl ThreadGroup {
    /// Creates an empty dispatch group.
    pub fn new() -> Self {
        unsafe extern "C" {
            fn dispatch_group_create() -> *mut c_void;
        }
        // SAFETY: Returns a newly retained `dispatch_group_t`.
        Self {
            raw: unsafe { dispatch_group_create() },
        }
    }

    /// Increments the group's outstanding count.
    pub fn enter(&self) {
        unsafe extern "C" {
            fn dispatch_group_enter(group: *mut c_void);
        }
        // SAFETY: `self.raw` is a live `dispatch_group_t`.
        unsafe { dispatch_group_enter(self.raw) };
    }

    /// Decrements the group's outstanding count.
    pub fn leave(&self) {
        unsafe extern "C" {
            fn dispatch_group_leave(group: *mut c_void);
        }
        // SAFETY: Caller balances each `leave` with a prior `enter`.
        unsafe { dispatch_group_leave(self.raw) };
    }

    /// Returns whether the group has zero outstanding entries without blocking.
    pub fn is_done(&self) -> bool {
        unsafe extern "C" {
            fn dispatch_group_wait(group: *mut c_void, timeout: u64) -> isize;
        }
        // SAFETY: `0` is `DISPATCH_TIME_NOW`.
        unsafe { dispatch_group_wait(self.raw, 0) == 0 }
    }

    /// Blocks until the group's outstanding count reaches zero.
    pub fn wait(&self) {
        unsafe extern "C" {
            fn dispatch_group_wait(group: *mut c_void, timeout: u64) -> isize;
        }
        // SAFETY: `u64::MAX` is `DISPATCH_TIME_FOREVER`.
        unsafe {
            let _ = dispatch_group_wait(self.raw, u64::MAX);
        }
    }
}

#[cfg(not(threads_pthread))]
impl Default for ThreadGroup {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(threads_pthread))]
impl Drop for ThreadGroup {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn dispatch_release(obj: *mut c_void);
        }
        if !self.raw.is_null() {
            // SAFETY: Releases the single owned retain from `dispatch_group_create`.
            unsafe { dispatch_release(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// SAFETY: `dispatch_group_t` is thread-safe for concurrent enter/leave/wait.
#[cfg(not(threads_pthread))]
unsafe impl Send for ThreadGroup {}
// SAFETY: `dispatch_group_t` synchronizes internally.
#[cfg(not(threads_pthread))]
unsafe impl Sync for ThreadGroup {}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn event_coalesces_signals_and_wakes_waiter() {
        let ev = ThreadsEvent::new();
        assert!(!ev.take());
        ev.signal();
        ev.signal();
        assert!(ev.take());
        assert!(!ev.take());
        ev.signal();
        ev.wait();
        assert!(!ev.take());
    }

    #[test]
    fn parallel_for_visits_every_index_once() {
        let sum = AtomicUsize::new(0);
        parallel_for(10_000, ThreadsPriority::Initiated, |i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10_000 * 9_999 / 2);
        parallel_for(0, ThreadsPriority::Initiated, |_| {
            panic!("empty parallel_for ran body");
        });
    }

    #[test]
    fn spawned_thread_runs_and_signals_event() {
        struct Payload {
            ran: AtomicBool,
            event: *mut ThreadsEvent,
        }
        extern "C" fn mark(ctx: *mut c_void) -> *mut c_void {
            // SAFETY: `ctx` stays on the caller's stack until `threads_event_wait` returns.
            unsafe {
                let p = &*ctx.cast::<Payload>();
                p.ran.store(true, Ordering::Release);
                threads_event_signal(p.event);
            }
            core::ptr::null_mut()
        }
        let event = threads_event_new();
        let payload = Payload {
            ran: AtomicBool::new(false),
            event,
        };
        // SAFETY: `payload` outlives `threads_event_wait(event)`.
        unsafe {
            threads_spawn(
                ThreadsPriority::Initiated,
                mark,
                (&raw const payload).cast_mut().cast::<c_void>(),
            );
            threads_event_wait(event);
            assert!(payload.ran.load(Ordering::Acquire));
            threads_event_free(event);
        }
        set_current_priority(ThreadsPriority::Interactive);
    }

    #[cfg(not(threads_pthread))]
    #[test]
    fn thread_group_tracks_entries_cleanly() {
        let g = ThreadGroup::new();
        assert!(g.is_done());
        g.enter();
        assert!(!g.is_done());
        g.leave();
        assert!(g.is_done());
        g.wait();
    }

    #[cfg(threads_pthread)]
    #[test]
    fn async_groups_meet_concurrently_and_notify_events() {
        use super::pthread_pool::{
            threads_async, threads_backend, threads_group_done, threads_group_enter,
            threads_group_free, threads_group_leave, threads_group_new, threads_group_notify,
            threads_group_wait,
        };
        use core::sync::atomic::AtomicUsize;

        static ASYNC_COUNT: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn bump(_ctx: *mut c_void) {
            ASYNC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        extern "C" fn meet(group: *mut c_void) {
            let g = group.cast::<ThreadsGroup>();
            // SAFETY: Caller entered `meeting` once per task and frees it after `group` drains.
            unsafe {
                threads_group_leave(g);
                threads_group_wait(g);
            }
        }
        extern "C" fn leave(group: *mut c_void) {
            // SAFETY: Caller entered `notified` before queueing `leave`.
            unsafe { threads_group_leave(group.cast::<ThreadsGroup>()) };
        }

        // SAFETY: Valid group and event handles created and released within this test.
        unsafe {
            assert!(!threads_backend().is_null());
            let group = threads_group_new();
            assert_ne!(threads_group_done(group), 0);
            threads_group_enter(group);
            assert_eq!(threads_group_done(group), 0);
            threads_group_leave(group);
            assert_ne!(threads_group_done(group), 0);

            ASYNC_COUNT.store(0, Ordering::Relaxed);
            for i in 0..1000usize {
                let prio = if i % 2 == 1 {
                    ThreadsPriority::Interactive
                } else {
                    ThreadsPriority::Initiated
                };
                threads_async(group, prio, core::ptr::null_mut(), bump);
            }
            threads_group_wait(group);
            assert_eq!(ASYNC_COUNT.load(Ordering::Acquire), 1000);

            let meeting = threads_group_new();
            for _ in 0..32 {
                threads_group_enter(meeting);
            }
            for _ in 0..32 {
                threads_async(
                    group,
                    ThreadsPriority::Initiated,
                    meeting.cast::<c_void>(),
                    meet,
                );
            }
            threads_group_wait(group);
            assert_ne!(threads_group_done(meeting), 0);
            threads_group_free(meeting);

            let event = threads_event_new();
            let notified = threads_group_new();
            threads_group_notify(notified, event);
            threads_event_wait(event);
            threads_group_enter(notified);
            threads_group_notify(notified, event);
            threads_async(
                core::ptr::null_mut(),
                ThreadsPriority::Initiated,
                notified.cast::<c_void>(),
                leave,
            );
            threads_event_wait(event);
            assert_ne!(threads_group_done(notified), 0);
            threads_group_free(notified);
            threads_event_free(event);
            threads_group_free(group);
        }
    }
}
