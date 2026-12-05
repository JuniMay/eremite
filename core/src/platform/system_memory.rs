//! macOS kernel memory counters, memory pressure levels, process footprint,
//! VM compressor occupancy, and `IOAccelerator` GPU driver memory queries.

use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use core::ptr;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::bytes::{FileCacheBytes, FreeBytes};

/// Mach host flavor selecting `vm_statistics64_data_t`.
const HOST_VM_INFO64: c_int = 4;
/// Word count (`sizeof(vm_statistics64_data_t) / sizeof(integer_t)`) on macOS arm64.
const HOST_VM_INFO64_COUNT: u32 = 104;
/// Byte size of `vm_statistics64_data_t` on macOS arm64.
const VM_STATS64_BYTES: usize = 416;
/// Byte offsets inside `vm_statistics64_data_t` verified against macOS SDK headers.
const OFF_VM_FREE: usize = 0;
const OFF_VM_WIRE: usize = 12;
const OFF_VM_SPEC: usize = 92;
const OFF_VM_COMPRESSIONS: usize = 104;
const OFF_VM_SWAPOUTS: usize = 120;
const OFF_VM_COMPRESSOR: usize = 128;
const OFF_VM_EXTERNAL: usize = 136;
const OFF_VM_UNCOMPRESSED: usize = 144;

/// Mach task flavor selecting `task_vm_info_data_t`.
const TASK_VM_INFO: c_int = 22;
/// Word count (`sizeof(task_vm_info_data_t) / sizeof(integer_t)`) on macOS arm64.
const TASK_VM_INFO_COUNT: u32 = 93;
/// Byte size of `task_vm_info_data_t` on macOS arm64.
const TASK_VM_INFO_BYTES: usize = 372;
/// Byte offsets inside `task_vm_info_data_t` verified against macOS SDK headers.
const OFF_TASK_COMPRESSED: usize = 120;
const OFF_TASK_COMPRESSED_PEAK: usize = 128;
const OFF_TASK_PHYS_FOOTPRINT: usize = 144;

/// Byte size of `struct xsw_usage` and offset of `xsu_used` on macOS arm64.
const XSW_USAGE_BYTES: usize = 32;
const OFF_XSW_USED: usize = 16;

/// `kCFNumberSInt64Type` from CoreFoundation.
const CF_NUMBER_SINT64_TYPE: isize = 4;
/// `kCFStringEncodingUTF8` from CoreFoundation.
const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
/// `kIOMainPortDefault` (`MACH_PORT_NULL`).
const IO_MAIN_PORT_DEFAULT: c_uint = 0;

/// Cached `IOAccelerator` IOKit service port (`0` before first successful match).
static ACCELERATOR_SERVICE: AtomicU32 = AtomicU32::new(0);

/// Kernel memory pressure levels matching macOS `kern.memorystatus_vm_pressure_level`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum SystemMemoryPressure {
    /// Memory is plentiful.
    #[default]
    Normal = 1,
    /// Memory runs short; kernel compresses and swaps more aggressively.
    Warning = 2,
    /// Memory is nearly exhausted; kernel may terminate processes.
    Critical = 4,
}

impl SystemMemoryPressure {
    /// Converts a raw kernel pressure integer into [`SystemMemoryPressure`].
    pub const fn from_raw(level: c_int) -> Self {
        match level {
            4 => Self::Critical,
            2 => Self::Warning,
            _ => Self::Normal,
        }
    }
}

/// Raw kernel page counters matching `SystemMemoryCounters` in C headers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SystemMemoryCounters {
    /// Free pages in bytes (including speculative file read-ahead pages).
    pub free: u64,
    /// File-backed cache excluding speculative pages, in bytes.
    pub file: u64,
    /// Physical bytes occupied by the kernel VM compressor.
    pub compressor: u64,
    /// Cumulative pages swapped out since boot.
    pub swapouts: u64,
    /// Cumulative pages compressed since boot.
    pub compressions: u64,
    /// Total installed physical RAM in bytes (`0` when unknown).
    pub total: u64,
}

impl SystemMemoryCounters {
    /// Returns [`FreeBytes`] wrapped in its domain newtype.
    pub const fn free_bytes(self) -> FreeBytes {
        FreeBytes::new(self.free)
    }

    /// Returns [`FileCacheBytes`] wrapped in its domain newtype.
    pub const fn file_cache_bytes(self) -> FileCacheBytes {
        FileCacheBytes::new(self.file)
    }
}

/// Extended system memory reading matching `SystemMemoryInfo` in C headers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SystemMemoryInfo {
    /// Total installed physical RAM in bytes.
    pub total: u64,
    /// Free pages in bytes.
    pub free: u64,
    /// File-backed cache excluding speculative pages, in bytes.
    pub file: u64,
    /// Wired pages in bytes.
    pub wired: u64,
    /// Physical bytes held by the kernel VM compressor.
    pub compressor: u64,
    /// Uncompressed bytes represented inside the VM compressor.
    pub compressed: u64,
    /// Active swap file usage in bytes.
    pub swap_used: u64,
    /// Cumulative pages swapped out since boot.
    pub swapouts: u64,
    /// Cumulative pages compressed since boot.
    pub compressions: u64,
    /// Current kernel memory pressure level.
    pub pressure: SystemMemoryPressure,
}

unsafe extern "C" {
    static vm_page_size: usize;
    fn mach_host_self() -> c_uint;
    fn mach_task_self() -> c_uint;
    fn host_statistics64(host: c_uint, flavor: c_int, out: *mut c_int, count: *mut u32) -> c_int;
    fn task_info(task: c_uint, flavor: c_int, out: *mut c_int, count: *mut u32) -> c_int;
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: c_uint, matching: *mut c_void) -> c_uint;
    fn IORegistryEntryCreateCFProperty(
        entry: c_uint,
        key: *const c_void,
        allocator: *const c_void,
        options: u32,
    ) -> *const c_void;
    fn CFStringCreateWithCString(
        alloc: *const c_void,
        c_str: *const c_char,
        encoding: u32,
    ) -> *const c_void;
    fn CFGetTypeID(cf: *const c_void) -> usize;
    fn CFDictionaryGetTypeID() -> usize;
    fn CFDictionaryGetValue(dict: *const c_void, key: *const c_void) -> *const c_void;
    fn CFNumberGetValue(number: *const c_void, kind: isize, out: *mut c_void) -> u8;
    fn CFRelease(cf: *const c_void);
}

/// Reads an aligned or unaligned `u32` from `buf` at byte offset `off`.
fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes(buf[off..off + 4].try_into().expect("4-byte slice"))
}

/// Reads an aligned or unaligned `u64` from `buf` at byte offset `off`.
fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_ne_bytes(buf[off..off + 8].try_into().expect("8-byte slice"))
}

/// Computes non-speculative file-backed page bytes from raw `vm_statistics64` bytes.
pub fn file_cache_from_vm_pages(
    external_pages: u64,
    speculative_pages: u64,
    page_size: u64,
) -> FileCacheBytes {
    FileCacheBytes::new(
        external_pages
            .saturating_sub(speculative_pages)
            .saturating_mul(page_size),
    )
}

/// Queries raw `vm_statistics64_data_t` bytes from the kernel.
fn read_vm_stats_raw() -> ([u8; VM_STATS64_BYTES], u64) {
    let mut raw = [0u8; VM_STATS64_BYTES];
    let mut count = HOST_VM_INFO64_COUNT;
    // SAFETY: Buffer size and count match macOS `HOST_VM_INFO64_COUNT` (416 bytes).
    let page = unsafe {
        host_statistics64(
            mach_host_self(),
            HOST_VM_INFO64,
            raw.as_mut_ptr().cast::<c_int>(),
            &mut count,
        );
        vm_page_size as u64
    };
    (raw, page)
}

/// Queries raw `task_vm_info_data_t` bytes for this process.
fn read_task_vm_raw() -> [u8; TASK_VM_INFO_BYTES] {
    let mut raw = [0u8; TASK_VM_INFO_BYTES];
    let mut count = TASK_VM_INFO_COUNT;
    // SAFETY: Buffer size and count match macOS `TASK_VM_INFO_COUNT` (372 bytes).
    unsafe {
        task_info(
            mach_task_self(),
            TASK_VM_INFO,
            raw.as_mut_ptr().cast::<c_int>(),
            &mut count,
        );
    }
    raw
}

/// Reads a `u64` sysctl value, returning `0` on failure.
fn sysctl_u64(name: &CStr) -> u64 {
    let mut value: u64 = 0;
    let mut len = core::mem::size_of::<u64>();
    // SAFETY: Valid NUL-terminated sysctl name and output buffer.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast::<c_void>(),
            &mut len,
            ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { value } else { 0 }
}

/// Reads the kernel's current page counters.
pub fn read_counters() -> SystemMemoryCounters {
    let (raw, page) = read_vm_stats_raw();
    let free = u64::from(read_u32(&raw, OFF_VM_FREE)).saturating_mul(page);
    let file = file_cache_from_vm_pages(
        u64::from(read_u32(&raw, OFF_VM_EXTERNAL)),
        u64::from(read_u32(&raw, OFF_VM_SPEC)),
        page,
    )
    .get();
    let compressor = u64::from(read_u32(&raw, OFF_VM_COMPRESSOR)).saturating_mul(page);
    SystemMemoryCounters {
        free,
        file,
        compressor,
        swapouts: read_u64(&raw, OFF_VM_SWAPOUTS),
        compressions: read_u64(&raw, OFF_VM_COMPRESSIONS),
        total: sysctl_u64(c"hw.memsize"),
    }
}

/// Reads extended system memory statistics including swap usage and pressure.
pub fn read_info() -> SystemMemoryInfo {
    let (raw, page) = read_vm_stats_raw();
    let mut swap_raw = [0u8; XSW_USAGE_BYTES];
    let mut swap_len = swap_raw.len();
    // SAFETY: Output buffer matches `struct xsw_usage` (32 bytes).
    unsafe {
        libc::sysctlbyname(
            c"vm.swapusage".as_ptr(),
            swap_raw.as_mut_ptr().cast::<c_void>(),
            &mut swap_len,
            ptr::null_mut(),
            0,
        );
    }
    SystemMemoryInfo {
        total: sysctl_u64(c"hw.memsize"),
        free: u64::from(read_u32(&raw, OFF_VM_FREE)).saturating_mul(page),
        file: file_cache_from_vm_pages(
            u64::from(read_u32(&raw, OFF_VM_EXTERNAL)),
            u64::from(read_u32(&raw, OFF_VM_SPEC)),
            page,
        )
        .get(),
        wired: u64::from(read_u32(&raw, OFF_VM_WIRE)).saturating_mul(page),
        compressor: u64::from(read_u32(&raw, OFF_VM_COMPRESSOR)).saturating_mul(page),
        compressed: read_u64(&raw, OFF_VM_UNCOMPRESSED).saturating_mul(page),
        swap_used: read_u64(&swap_raw, OFF_XSW_USED),
        swapouts: read_u64(&raw, OFF_VM_SWAPOUTS),
        compressions: read_u64(&raw, OFF_VM_COMPRESSIONS),
        pressure: read_pressure(),
    }
}

/// Reads macOS's current VM memory pressure level.
pub fn read_pressure() -> SystemMemoryPressure {
    let mut level: c_int = SystemMemoryPressure::Normal as c_int;
    let mut len = core::mem::size_of::<c_int>();
    // SAFETY: Output buffer holds one `c_int`.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&raw mut level).cast::<c_void>(),
            &mut len,
            ptr::null_mut(),
            0,
        )
    };
    if rc == 0 {
        SystemMemoryPressure::from_raw(level)
    } else {
        SystemMemoryPressure::Normal
    }
}

/// Returns this process's physical memory footprint (`task_vm_info.phys_footprint`).
pub fn read_footprint() -> u64 {
    read_u64(&read_task_vm_raw(), OFF_TASK_PHYS_FOOTPRINT)
}

/// Returns this process's bytes stored in the VM compressor (`peak` selects peak).
pub fn read_compressed(peak: bool) -> u64 {
    let raw = read_task_vm_raw();
    read_u64(
        &raw,
        if peak {
            OFF_TASK_COMPRESSED_PEAK
        } else {
            OFF_TASK_COMPRESSED
        },
    )
}

/// Returns `IOAccelerator`'s `"In use system memory"` statistic in bytes (`0` if unavailable).
pub fn read_gpu_driver_bytes() -> u64 {
    let mut acc = ACCELERATOR_SERVICE.load(Ordering::Acquire);
    if acc == 0 {
        // SAFETY: `IOServiceGetMatchingService` consumes the dictionary returned by `IOServiceMatching`.
        acc = unsafe {
            let matching = IOServiceMatching(c"IOAccelerator".as_ptr());
            if matching.is_null() {
                0
            } else {
                IOServiceGetMatchingService(IO_MAIN_PORT_DEFAULT, matching)
            }
        };
        if acc != 0 {
            ACCELERATOR_SERVICE.store(acc, Ordering::Release);
        }
    }
    if acc == 0 {
        return 0;
    }
    let mut value: i64 = 0;
    // SAFETY: Releases every CoreFoundation object created with `Create` rules.
    unsafe {
        let perf_key = CFStringCreateWithCString(
            ptr::null(),
            c"PerformanceStatistics".as_ptr(),
            CF_STRING_ENCODING_UTF8,
        );
        if perf_key.is_null() {
            return 0;
        }
        let dict = IORegistryEntryCreateCFProperty(acc, perf_key, ptr::null(), 0);
        CFRelease(perf_key);
        if !dict.is_null() {
            if CFGetTypeID(dict) == CFDictionaryGetTypeID() {
                let mem_key = CFStringCreateWithCString(
                    ptr::null(),
                    c"In use system memory".as_ptr(),
                    CF_STRING_ENCODING_UTF8,
                );
                if !mem_key.is_null() {
                    let num = CFDictionaryGetValue(dict, mem_key);
                    if !num.is_null() {
                        let _ = CFNumberGetValue(
                            num,
                            CF_NUMBER_SINT64_TYPE,
                            (&raw mut value).cast::<c_void>(),
                        );
                    }
                    CFRelease(mem_key);
                }
            }
            CFRelease(dict);
        }
    }
    u64::try_from(value).unwrap_or(0)
}

// ---- Temporary C-ABI compatibility exports ----

/// C-ABI `system_memory_read_counters`.
#[unsafe(no_mangle)]
pub extern "C" fn system_memory_read_counters() -> SystemMemoryCounters {
    read_counters()
}

/// C-ABI `system_memory_read_info`.
///
/// # Safety
/// `out` must be null or point to a writable [`SystemMemoryInfo`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn system_memory_read_info(out: *mut SystemMemoryInfo) {
    if !out.is_null() {
        // SAFETY: Caller supplies a valid writable `SystemMemoryInfo`.
        unsafe { *out = read_info() };
    }
}

/// C-ABI `system_memory_pressure`.
#[unsafe(no_mangle)]
pub extern "C" fn system_memory_pressure() -> SystemMemoryPressure {
    read_pressure()
}

/// C-ABI `system_memory_footprint`.
#[unsafe(no_mangle)]
pub extern "C" fn system_memory_footprint() -> u64 {
    read_footprint()
}

/// C-ABI `system_memory_compressed`.
#[unsafe(no_mangle)]
pub extern "C" fn system_memory_compressed(peak: c_int) -> u64 {
    read_compressed(peak != 0)
}

/// C-ABI `system_memory_gpu_driver`.
#[unsafe(no_mangle)]
pub extern "C" fn system_memory_gpu_driver() -> u64 {
    read_gpu_driver_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_cache_subtracts_speculative_pages_without_underflow() {
        assert_eq!(file_cache_from_vm_pages(100, 30, 16_384).get(), 70 * 16_384);
        assert_eq!(file_cache_from_vm_pages(20, 50, 16_384).get(), 0);
    }

    #[test]
    fn live_counters_and_footprint_are_internally_consistent() {
        let info = read_info();
        assert!(info.total > 0);
        assert!(info.free <= info.total);
        assert!(info.file <= info.total);
        assert!(info.wired <= info.total);
        assert!(info.free.saturating_add(info.file) <= info.total);
        assert!(matches!(
            info.pressure,
            SystemMemoryPressure::Normal
                | SystemMemoryPressure::Warning
                | SystemMemoryPressure::Critical
        ));
        let c1 = read_counters();
        let c2 = read_counters();
        assert!(c2.swapouts >= c1.swapouts);
        assert!(c2.compressions >= c1.compressions);
        assert!(read_compressed(true) >= read_compressed(false));
        let before = read_footprint();
        assert!(before > 0);
        // Touch 64 MiB and confirm phys_footprint climbs by at least 48 MiB.
        const TOUCHED: usize = 64 << 20;
        const LEAST_RISE: u64 = 48 << 20;
        let mut buf = vec![1u8; TOUCHED];
        let mut sum: usize = 0;
        // SAFETY: `vm_page_size` is a non-zero immutable kernel constant.
        let step = unsafe { vm_page_size }.max(4096);
        let mut i = 0;
        while i < buf.len() {
            sum += usize::from(core::hint::black_box(buf[i]));
            buf[i] = 2;
            i += step;
        }
        assert!(sum > 0);
        let after = read_footprint();
        assert!(
            after >= before + LEAST_RISE,
            "before={before} after={after}"
        );
        drop(buf);
    }
}
