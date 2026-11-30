#include "engine/io.h"
#include "base/error.h"
#include "platform/threads.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void io_read_piece(void *pieces, size_t i) {
  IoPiece *p = (IoPiece *)pieces + i;
  for (uint64_t got = 0; got < p->len;) {
    ssize_t r = pread(p->fd, p->dst + got, p->len - got, p->off + got);
    if (r < 0) {
      if (errno == EINTR) continue;
      die("read failed at offset %llu", (unsigned long long)(p->off + got));
    }
    if (!r) {
      if (got < p->min_len)
        die("truncated read at offset %llu: got %llu of %llu required bytes",
            (unsigned long long)p->off, (unsigned long long)got,
            (unsigned long long)p->min_len);
      memset(p->dst + got, 0, p->len - got);
      break;
    }
    got += (uint64_t)r;
  }
}

int io_split(IoPiece *out, int fd, uint64_t off, uint64_t len, uint8_t *dst,
             uint32_t *at) {
  uint64_t payload_end = 0;
  if (__builtin_add_overflow(off, len, &payload_end))
    die("io_split: offset overflow");
  uint64_t a = off & ~(IO_SECTOR - 1);
  uint64_t padded_end = 0;
  if (__builtin_add_overflow(payload_end, IO_SECTOR - 1, &padded_end))
    die("io_split: sector alignment overflow");
  uint64_t e = padded_end & ~(IO_SECTOR - 1);
  int n = 0;
  *at = (uint32_t)(off - a);
  for (uint64_t p = a; p < e; p += IO_PIECE) {
    uint64_t plen = e - p < IO_PIECE ? e - p : IO_PIECE;
    uint64_t min_len = 0;
    if (payload_end > p) {
      uint64_t rem = payload_end - p;
      min_len = rem < plen ? rem : plen;
    }
    out[n++] = (IoPiece){.fd = fd,
                         .off = p,
                         .len = plen,
                         .min_len = min_len,
                         .dst = dst + (p - a)};
  }
  return n;
}

void io_read(int fd, uint64_t off, uint64_t len, Buf *dst) {
  int n = (len + 2 * IO_SECTOR) / IO_PIECE + 2;
  IoPiece *p = xmalloc(n * sizeof *p);
  n = io_split(p, fd, off, len, dst->ptr, &dst->off);
  if (dst->off + len > dst->size) die("io_read: buffer too small");
  threads_apply(n, THREADS_INITIATED, p, io_read_piece);
  free(p);
}

// One unique row to read from the shared file descriptor.
typedef struct {
  // Byte offset of the row in the file.
  uint64_t off;
  // Destination pointer for the row's bytes.
  uint8_t *dst;
} Row;

// A run of sorted unique rows whose 4 KiB blocks overlap or touch.
typedef struct {
  // Index of the first row in the sorted unique row array.
  uint32_t first;
  // Number of consecutive unique rows read together.
  uint32_t count;
} RowSpan;

// A row is read in whole 4 KiB blocks (the file system's block size), which
// uncached reads also take past the page cache.
static constexpr uint64_t FILE_BLOCK = 4096;

// Maximum coalesced read size per span (64 KiB, four 16 KiB sectors).
static constexpr uint64_t COALESCE_MAX = 4 * IO_SECTOR;

// Bit shift separating the row index from its original position inside key[].
static constexpr int KEY_ROW_SHIFT = 20;

// Bit mask extracting the original position (below 2^20) from key[].
static constexpr uint64_t KEY_POS_MASK = (1ull << KEY_ROW_SHIFT) - 1;

// Maximum row count supported by the 20-bit position packing in key[].
static constexpr int MAX_ROW_BATCH = 1 << KEY_ROW_SHIFT;

// Radix digit width in bits for LSD radix sort of row keys.
static constexpr int RADIX_BITS = 8;

// Number of buckets per LSD radix sort pass.
static constexpr int RADIX_BUCKETS = 1 << RADIX_BITS;

// Reads one coalesced span of sorted unique rows with a single aligned pread.
static void read_span(int fd, uint32_t rowbytes, const Row *rows,
                      RowSpan span) {
  _Alignas(16384) uint8_t tmp[COALESCE_MAX];
  const Row *first = &rows[span.first];
  const Row *last = &rows[span.first + span.count - 1];
  uint64_t a = first->off & ~(FILE_BLOCK - 1);
  uint64_t end_byte = last->off + rowbytes;
  uint64_t e = (end_byte + FILE_BLOCK - 1) & ~(FILE_BLOCK - 1);
  if (e - a > sizeof tmp) die("io_read_rows: row too long");
  uint64_t need = end_byte - a;
  uint64_t got = 0;
  while (got < need) {
    ssize_t nread = pread(fd, tmp + got, (size_t)(e - a - got), a + got);
    if (nread <= 0) die("read failed at offset %llu", a + got);
    got += (uint64_t)nread;
  }
  for (uint32_t j = 0; j < span.count; j++) {
    const Row *row = &rows[span.first + j];
    memcpy(row->dst, tmp + (row->off - a), rowbytes);
  }
}

// Rows are small random reads, whose speed is the number in flight: 64 lanes
// read them, and the threads layer adds threads while lanes wait in pread.
static constexpr int LANES = 64;

// Per-worker slice of coalesced row spans.
typedef struct {
  // File descriptor shared by every row in the batch.
  int fd;
  // Byte length of each row.
  uint32_t rowbytes;
  // Sorted unique rows array.
  const Row *rows;
  // Coalesced spans array.
  const RowSpan *spans;
  // Total coalesced spans, this worker's first span, and worker stride.
  int n, lane, lanes;
} Lane;

uint64_t io_read_rows_memory(int rows) {
  return (uint64_t)rows * (sizeof(uint64_t) + sizeof(Row) + sizeof(RowSpan));
}

// Reads every span assigned to one worker lane.
static void read_lane(void *ctx) {
  Lane *l = ctx;
  for (int i = l->lane; i < l->n; i += l->lanes)
    read_span(l->fd, l->rowbytes, l->rows, l->spans[i]);
}

// Rows up to this count avoid heap allocation and use insertion sort.
static constexpr int SMALL_ROW_BATCH = 64;

// Sorts small key arrays in ascending order in place.
static void sort_small(uint64_t *key, int n) {
  for (int i = 1; i < n; i++) {
    uint64_t v = key[i];
    int j = i;
    while (j > 0 && key[j - 1] > v) key[j] = key[j - 1], j--;
    key[j] = v;
  }
}

// Stably sorts key[0..n-1] by the row index stored above KEY_ROW_SHIFT using
// scratch[0..n-1]. Since input positions below KEY_ROW_SHIFT are ascending,
// equal rows keep ascending positions.
static void sort_keys(uint64_t *key, uint64_t *scratch, int n,
                      uint64_t key_or) {
  uint64_t *src = key, *dst = scratch;
  for (int shift = KEY_ROW_SHIFT; shift < 64; shift += RADIX_BITS) {
    if (!((key_or >> shift) & (RADIX_BUCKETS - 1))) continue;
    int count[RADIX_BUCKETS] = {0};
    for (int i = 0; i < n; i++)
      count[(src[i] >> shift) & (RADIX_BUCKETS - 1)]++;
    int sum = 0;
    for (int b = 0; b < RADIX_BUCKETS; b++) {
      int c = count[b];
      count[b] = sum;
      sum += c;
    }
    for (int i = 0; i < n; i++)
      dst[count[(src[i] >> shift) & (RADIX_BUCKETS - 1)]++] = src[i];
    uint64_t *tmp = src;
    src = dst;
    dst = tmp;
  }
  if (src != key) memcpy(key, src, (size_t)n * sizeof *key);
}

// A row requested more than once is read once and copied: a prompt repeats
// many of its n-grams.
void io_read_rows(int fd, uint64_t base, uint32_t rowbytes, const int64_t *rows,
                  int n, uint8_t *dst) {
  if (n <= 0) return;
  if (n == 1) {
    Row single = {base + (uint64_t)rows[0] * rowbytes, dst};
    read_span(fd, rowbytes, &single, (RowSpan){0, 1});
    return;
  }
  if (n >= MAX_ROW_BATCH) die("io_read_rows: too many rows");
  static_assert(sizeof(Row) >= sizeof(uint64_t),
                "Row storage holds radix sort scratch keys");
  uint64_t key_stack[SMALL_ROW_BATCH];
  Row row_stack[SMALL_ROW_BATCH];
  RowSpan span_stack[SMALL_ROW_BATCH];
  uint64_t *key =
      n <= SMALL_ROW_BATCH ? key_stack : xmalloc((size_t)n * sizeof *key);
  Row *r = n <= SMALL_ROW_BATCH ? row_stack : xmalloc((size_t)n * sizeof *r);
  uint64_t key_or = 0;
  for (int i = 0; i < n; i++) {
    uint64_t k = (uint64_t)rows[i] << KEY_ROW_SHIFT | (uint64_t)i;
    key[i] = k;
    key_or |= k;
  }
  if (n <= SMALL_ROW_BATCH)
    sort_small(key, n);
  else
    sort_keys(key, (uint64_t *)r, n, key_or);
  int u = 0;
  for (int i = 0; i < n; i++)
    if (!i || key[i] >> KEY_ROW_SHIFT != key[i - 1] >> KEY_ROW_SHIFT) {
      uint64_t at = key[i] & KEY_POS_MASK;
      r[u++] = (Row){base + (uint64_t)rows[at] * rowbytes, dst + at * rowbytes};
    }
  RowSpan *spans =
      u <= SMALL_ROW_BATCH ? span_stack : xmalloc((size_t)u * sizeof *spans);
  int nspan = 0;
  for (int i = 0; i < u;) {
    uint64_t a = r[i].off & ~(FILE_BLOCK - 1);
    uint64_t e = (r[i].off + rowbytes + FILE_BLOCK - 1) & ~(FILE_BLOCK - 1);
    if (e - a > COALESCE_MAX) die("io_read_rows: row too long");
    int j = i + 1;
    while (j < u) {
      uint64_t na = r[j].off & ~(FILE_BLOCK - 1);
      uint64_t ne = (r[j].off + rowbytes + FILE_BLOCK - 1) & ~(FILE_BLOCK - 1);
      if (na > e || ne - a > COALESCE_MAX) break;
      if (ne > e) e = ne;
      j++;
    }
    spans[nspan++] = (RowSpan){(uint32_t)i, (uint32_t)(j - i)};
    i = j;
  }
  if (nspan == 1) {
    read_span(fd, rowbytes, r, spans[0]);
  } else {
    Lane lane[LANES];
    int k = nspan < LANES ? nspan : LANES;
    ThreadsGroup *g = threads_group_new();
    for (int j = 0; j < k; j++) {
      lane[j] = (Lane){fd, rowbytes, r, spans, nspan, j, k};
      threads_async(g, THREADS_INITIATED, &lane[j], read_lane);
    }
    threads_group_wait(g);
    threads_group_free(g);
  }
  for (int i = 1, first = (int)(key[0] & KEY_POS_MASK); i < n; i++) {
    int at = (int)(key[i] & KEY_POS_MASK);
    if (key[i] >> KEY_ROW_SHIFT == key[i - 1] >> KEY_ROW_SHIFT)
      memcpy(dst + (uint64_t)at * rowbytes, dst + (uint64_t)first * rowbytes,
             rowbytes);
    else
      first = at;
  }
  if (u > SMALL_ROW_BATCH) free(spans);
  if (n > SMALL_ROW_BATCH) {
    free(key);
    free(r);
  }
}
