#include "engine/gguf.h"
#include "base/error.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// A file's header holds key-value pairs, which are skipped except for the
// data's alignment, and then the tensors' names, dimensions, types and
// offsets from the aligned start of the data.

// Number of defined GGUF metadata value types (0..12).
static constexpr uint32_t GGUF_TYPE_COUNT = 13;

// GGUF metadata value type tags used while walking the header.
static constexpr uint32_t GGUF_TYPE_UINT32 = 4, GGUF_TYPE_STRING = 8,
                          GGUF_TYPE_ARRAY = 9;

// Default GGUF tensor data alignment in bytes when general.alignment is unset.
static constexpr uint64_t GGUF_DEFAULT_ALIGNMENT = 32;

// Initial header read buffer size in bytes (1 MiB).
static constexpr uint64_t GGUF_INITIAL_BUFFER = 1ull << 20;

// Upper bound on a GGUF header size in bytes (256 MiB).
static constexpr uint64_t GGUF_MAX_HEADER_BYTES = 256ull * 1024ull * 1024ull;

// Maximum nesting depth for GGUF array values.
static constexpr uint32_t GGUF_MAX_ARRAY_DEPTH = 32;

// Maximum tensor rank stored in GgufTensor.ne.
static constexpr uint32_t GGUF_MAX_DIMS = 4;

// Minimum encoded size of one GGUF tensor descriptor in bytes (name length +
// rank + type + offset).
static constexpr uint64_t GGUF_MIN_TENSOR_DESC_BYTES = 8 + 4 + 4 + 8;

// Maximum path buffer length when expanding split GGUF shard names.
static constexpr size_t GGUF_PATH_CAP = 4096;

// Elements packed into one quantized block of the supported ggml types.
static constexpr uint64_t GGUF_QUANT_BLOCK = 256;

// Bytes per 256-element block for each supported quantized ggml type.
static constexpr uint64_t GG_Q2_K_BYTES = 84, GG_Q6_K_BYTES = 210,
                          GG_IQ2_XXS_BYTES = 66, GG_IQ2_XS_BYTES = 74,
                          GG_IQ3_XXS_BYTES = 98, GG_IQ1_S_BYTES = 50,
                          GG_IQ2_S_BYTES = 82, GG_IQ1_M_BYTES = 56;

// A tensor, its name, and its declared rank.
typedef struct {
  // Tensor name in the GGUF header.
  char *name;
  // Tensor location, shape, type, and shard size.
  GgufTensor t;
  // Declared dimension count (0..GGUF_MAX_DIMS).
  uint32_t nd;
} GgEntry;

// Returns the bytes per 256-element block for a supported quantized ggml type,
// or 0 for other ggml types.
static uint64_t gguf_block_bytes(int type) {
  switch (type) {
  case GG_Q2_K: return GG_Q2_K_BYTES;
  case GG_Q6_K: return GG_Q6_K_BYTES;
  case GG_IQ2_XXS: return GG_IQ2_XXS_BYTES;
  case GG_IQ2_XS: return GG_IQ2_XS_BYTES;
  case GG_IQ3_XXS: return GG_IQ3_XXS_BYTES;
  case GG_IQ1_S: return GG_IQ1_S_BYTES;
  case GG_IQ2_S: return GG_IQ2_S_BYTES;
  case GG_IQ1_M: return GG_IQ1_M_BYTES;
  default: return 0;
  }
}

// Computes exact payload byte length for a supported 256-element block tensor.
// Returns 1 if the type is known and the shape is valid (setting *out_bytes),
// 0 if the type is unknown to this table, or -1 if the shape is invalid or
// overflows.
static int gguf_known_tensor_bytes(const GgEntry *e, uint64_t *out_bytes) {
  uint64_t block_bytes = gguf_block_bytes(e->t.type);
  if (!block_bytes) return 0;
  if (e->nd == 0) {
    *out_bytes = 0;
    return 1;
  }
  if (e->t.ne[0] % GGUF_QUANT_BLOCK != 0) return -1;
  uint64_t blocks = e->t.ne[0] / GGUF_QUANT_BLOCK;
  for (uint32_t d = 1; d < e->nd; d++) {
    if (__builtin_mul_overflow(blocks, e->t.ne[d], &blocks)) return -1;
  }
  if (__builtin_mul_overflow(blocks, block_bytes, out_bytes)) return -1;
  return 1;
}

struct GgufFiles {
  // The added tensors, and how many there are.
  GgEntry *gg;
  int ngg;
};

// A header reader: the bytes read so far, in growing chunks, and the position.
typedef struct {
  // Open GGUF file descriptor.
  int fd;
  // Total file length in bytes from fstat.
  uint64_t file_size;
  // Buffered header bytes.
  uint8_t *b;
  // Allocated buffer capacity, bytes read into b, and current read cursor.
  uint64_t cap, n, at;
} Rd;

static const uint8_t *take_bytes(Rd *r, uint64_t n) {
  if (n > r->file_size - r->at) die("GGUF header truncated");
  uint64_t need = r->at + n;
  if (need > GGUF_MAX_HEADER_BYTES) die("GGUF header exceeds limit");
  if (need > r->cap) {
    uint64_t want = r->cap ? r->cap : GGUF_INITIAL_BUFFER;
    while (want < need) {
      if (want > GGUF_MAX_HEADER_BYTES / 2) {
        want = GGUF_MAX_HEADER_BYTES;
        break;
      }
      want *= 2;
    }
    uint8_t *grown = realloc(r->b, (size_t)want);
    if (!grown) die("out of memory reading GGUF header");
    r->b = grown;
    r->cap = want;
  }
  while (r->n < need) {
    ssize_t got =
        pread(r->fd, r->b + r->n, (size_t)(r->cap - r->n), (off_t)r->n);
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) die("GGUF header truncated");
    r->n += (uint64_t)got;
  }
  uint64_t start = r->at;
  r->at = need;
  return r->b + start;
}

static uint64_t rd_u(Rd *r, int n) {
  uint64_t v = 0;
  memcpy(&v, take_bytes(r, (uint64_t)n), (size_t)n);
  return v;
}

static char *rd_str(Rd *r) {
  uint64_t n = rd_u(r, 8);
  const uint8_t *bytes = take_bytes(r, n);
  char *s = xmalloc((size_t)n + 1);
  if (n > 0) memcpy(s, bytes, (size_t)n);
  s[n] = 0;
  return s;
}

// Skips a value of the type: a scalar, a string (8), or an array (9).
static void rd_skip(Rd *r, uint32_t type, uint32_t depth) {
  static const uint8_t size[GGUF_TYPE_COUNT] = {1, 1, 2, 2, 4, 4, 4,
                                                1, 0, 0, 8, 8, 8};
  if (depth >= GGUF_MAX_ARRAY_DEPTH) die("GGUF: array nesting too deep");
  if (type == GGUF_TYPE_STRING) {
    take_bytes(r, rd_u(r, 8));
  } else if (type == GGUF_TYPE_ARRAY) {
    uint32_t t = (uint32_t)rd_u(r, 4);
    uint64_t n = rd_u(r, 8);
    if (t >= GGUF_TYPE_COUNT) die("GGUF: unknown array element type %u", t);
    if (t == GGUF_TYPE_STRING || t == GGUF_TYPE_ARRAY) {
      for (uint64_t i = 0; i < n; i++) rd_skip(r, t, depth + 1);
    } else {
      uint64_t total = 0;
      if (__builtin_mul_overflow(n, (uint64_t)size[t], &total))
        die("GGUF: array byte count overflow");
      take_bytes(r, total);
    }
  } else if (type < GGUF_TYPE_COUNT) {
    take_bytes(r, size[type]);
  } else {
    die("GGUF: unknown value type %u", type);
  }
}

static void add_file(GgufFiles *files, const char *path) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) die("cannot open %s", path);
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0)
    die("cannot inspect %s", path);
  Rd r = {.fd = fd, .file_size = (uint64_t)st.st_size};
  if (memcmp(take_bytes(&r, 4), "GGUF", 4) || rd_u(&r, 4) != 3)
    die("%s: not a GGUF file of version 3", path);
  uint64_t nt = rd_u(&r, 8), nkv = rd_u(&r, 8);
  uint64_t align = GGUF_DEFAULT_ALIGNMENT;
  for (uint64_t i = 0; i < nkv; i++) {
    char *key = rd_str(&r);
    uint32_t type = (uint32_t)rd_u(&r, 4);
    if (!strcmp(key, "general.alignment") && type == GGUF_TYPE_UINT32) {
      align = rd_u(&r, 4);
      if (align == 0 || (align & (align - 1)) != 0)
        die("%s: invalid GGUF alignment %llu", path, (unsigned long long)align);
    } else {
      rd_skip(&r, type, 0);
    }
    free(key);
  }
  uint64_t max_tensors = (r.file_size - r.at) / GGUF_MIN_TENSOR_DESC_BYTES;
  if (nt > max_tensors || nt > (uint64_t)(INT_MAX - files->ngg))
    die("%s: invalid tensor count %llu", path, (unsigned long long)nt);
  size_t total_entries = (size_t)files->ngg + (size_t)nt;
  size_t alloc_bytes = 0;
  if (__builtin_mul_overflow(total_entries, sizeof *files->gg, &alloc_bytes))
    die("out of memory for the tensors of %s", path);
  if (total_entries > 0) {
    GgEntry *grown = realloc(files->gg, alloc_bytes);
    if (!grown) die("out of memory for the tensors of %s", path);
    files->gg = grown;
  }
  int first_index = files->ngg;
  for (uint64_t i = 0; i < nt; i++) {
    GgEntry *e = &files->gg[files->ngg++];
    e->name = rd_str(&r);
    uint32_t nd = (uint32_t)rd_u(&r, 4);
    if (nd > GGUF_MAX_DIMS)
      die("%s: tensor %s has invalid rank %u", path, e->name, nd);
    e->nd = nd;
    memset(e->t.ne, 0, sizeof e->t.ne);
    for (uint32_t d = 0; d < nd; d++) e->t.ne[d] = rd_u(&r, 8);
    e->t.type = (uint32_t)rd_u(&r, 4);
    e->t.off = rd_u(&r, 8);
    e->t.file_size = r.file_size;
    e->t.fd = r.fd;
  }
  if (nt > 0) {
    uint64_t rem = r.at % align;
    uint64_t pad = rem ? (align - rem) : 0;
    uint64_t data = 0;
    if (__builtin_add_overflow(r.at, pad, &data) || data > r.file_size)
      die("%s: GGUF data section starts past end of file", path);
    uint64_t data_bytes = r.file_size - data;
    for (int i = first_index; i < files->ngg; i++) {
      GgEntry *e = &files->gg[i];
      if (e->t.off > data_bytes)
        die("%s: tensor %s offset past end of file", path, e->name);
      uint64_t tensor_bytes = 0;
      int sized = gguf_known_tensor_bytes(e, &tensor_bytes);
      if (sized < 0)
        die("%s: tensor %s has invalid quantized shape", path, e->name);
      if (sized > 0 && tensor_bytes > data_bytes - e->t.off)
        die("%s: tensor %s extends past end of file", path, e->name);
      e->t.off += data;
    }
  }
  free(r.b);
  fcntl(r.fd, F_NOCACHE, 1);
}

GgufFiles *gguf_files_new(void) { return xmalloc(sizeof(GgufFiles)); }

void gguf_files_add(GgufFiles *files, const char *path) {
  const char *of = strstr(path, "-of-");
  int n = of ? atoi(of + 4) : 0;
  if (!of || of - path < 5 || n <= 0) {
    add_file(files, path);
    return;
  }
  // A shard that was not downloaded is left out, such as the one with the
  // Engram tables.
  char p[GGUF_PATH_CAP];
  for (int i = 1; i <= n; i++) {
    int pn =
        snprintf(p, sizeof p, "%.*s%05d%s", (int)(of - path - 5), path, i, of);
    if (pn < 0 || (size_t)pn >= sizeof p) die("GGUF shard path too long");
    if (!access(p, R_OK)) add_file(files, p);
  }
}

int gguf_files_find(const GgufFiles *files, const char *name, GgufTensor *t) {
  for (int i = 0; i < files->ngg; i++)
    if (!strcmp(files->gg[i].name, name)) return *t = files->gg[i].t, 1;
  return 0;
}

int gguf_tensor_fits(const GgufTensor *t, uint64_t bytes) {
  return t && t->off <= t->file_size && bytes <= t->file_size - t->off;
}

void gguf_files_free(GgufFiles *files) {
  for (int i = 0; i < files->ngg; i++) free(files->gg[i].name);
  free(files->gg);
  free(files);
}
