#ifndef EREMITE_OBJC_SHIM_H
#define EREMITE_OBJC_SHIM_H

#include <stddef.h>
#include <stdint.h>

// Minimal C declarations for the Rust functions called by core/objc/ shims.

// Opaque memory slot accounting handle owned by eremite-core::memory.
typedef struct MemorySlot MemorySlot;

// Opaque event handle owned by eremite-core::platform::threads.
typedef struct ThreadsEvent ThreadsEvent;

// Admission policy controlling what adding memory may evict.
typedef enum {
  // Needed memory; may evict any idle slot.
  MEMORY_REQUIRED = 0,
  // Cache growth; may evict eligible idle slots of other accounts.
  MEMORY_CACHE = 1,
  // Optional memory; evicts nothing and keeps its own size free above reserve.
  MEMORY_SPECULATIVE = 2,
  // Shrinkable workspace; may evict only dependent idle slots.
  MEMORY_WORKSPACE = 3,
} MemoryAdmission;

// Terminates the process after printing "eremite: " and the formatted message.
[[noreturn]] void die(const char *fmt, ...)
    __attribute__((format(printf, 1, 2)));

// Allocates n zeroed bytes (or 1 when n is 0), terminating on failure.
void *xmalloc(size_t n);

// Returns monotonic clock seconds from an arbitrary origin.
double now(void);

// Returns nonzero once a shutdown request has been recorded.
int shutdown_requested(void);

// Claims bytes in slot under admission mode; returns nonzero on success.
int memory_claim(MemorySlot *slot, uint64_t bytes, MemoryAdmission mode);

// Waits for returning memory while claiming required bytes in slot.
int memory_wait_for_claim(MemorySlot *slot, uint64_t bytes);

// Releases bytes previously claimed in slot.
void memory_release(MemorySlot *slot, uint64_t bytes);

// Signals target event to wake a waiting thread or pass.
void threads_event_signal(ThreadsEvent *event);

#endif
