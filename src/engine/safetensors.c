#include "engine/safetensors.h"
#include "base/error.h"
#include "base/file.h"
#include "base/json.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// Every tensor of every file, by name, in a hash table with linear probing.

// The initial capacity when storing header metadata entries.
static constexpr size_t METADATA_INITIAL_CAPACITY = 8;

// Byte width of the little-endian header length prefix in a safetensors file.
static constexpr uint64_t SAFETENSORS_PREFIX_BYTES = 8;

// Upper bound on a safetensors JSON header length (100 MiB).
static constexpr uint64_t SAFETENSORS_MAX_HEADER_BYTES =
    100ull * 1024ull * 1024ull;

// Largest integer represented exactly by an IEEE 754 binary64 value (2^53).
static constexpr double MAX_EXACT_JSON_U64 = 9007199254740992.0;

// Maximum path buffer length when joining shard paths under a directory.
static constexpr size_t SHARD_PATH_CAP = 4096;

// A tensor entry in the hash table.
typedef struct {
  // The tensor's name.
  const char *name;
  // The tensor's location, type and shape.
  Tensor t;
} Entry;

// A string entry from a header's __metadata__ object.
typedef struct {
  // The entry's key.
  char *key;
  // The entry's string value.
  char *value;
} Metadata;

// A checkpoint's tensor table, open files and header metadata.
struct TensorIndex {
  // Open-addressed table of tensors by name.
  Entry *table;
  // Number of slots in table, always a power of two.
  size_t capacity;
  // Number of occupied slots in table.
  size_t count;
  // Open file descriptors for the checkpoint's safetensors files.
  int *fds;
  // Number of open file descriptors in fds and allocated capacity.
  int nfiles, fds_capacity;
  // Header metadata entries read from the opened files.
  Metadata *metadata;
  // Number of stored metadata entries and the allocated capacity.
  size_t metadata_count, metadata_capacity;
};

static uint64_t hash(const char *s) {
  uint64_t h = 1469598103934665603ull;
  while (*s) h = (h ^ (uint8_t)*s++) * 1099511628211ull;
  return h;
}

static Entry *slot_in(Entry *table, size_t capacity, const char *name) {
  size_t i = hash(name) & (capacity - 1);
  while (table[i].name && strcmp(table[i].name, name))
    i = (i + 1) & (capacity - 1);
  return &table[i];
}

static Entry *slot(const TensorIndex *index, const char *name) {
  return slot_in(index->table, index->capacity, name);
}

// Doubles the open-addressed hash table capacity and rehashes existing entries.
static void grow_table(TensorIndex *index) {
  size_t next_cap = 0;
  if (__builtin_mul_overflow(index->capacity, (size_t)2, &next_cap))
    die("safetensors tensor table overflow");
  Entry *next = xmalloc(next_cap * sizeof *next);
  for (size_t i = 0; i < index->capacity; i++) {
    if (!index->table[i].name) continue;
    *slot_in(next, next_cap, index->table[i].name) = index->table[i];
  }
  free(index->table);
  index->table = next;
  index->capacity = next_cap;
}

// Appends an open shard file descriptor to index, growing the array if full.
static void push_fd(TensorIndex *index, int fd) {
  if (index->nfiles == index->fds_capacity) {
    int next_cap = index->fds_capacity ? index->fds_capacity * 2 : 4;
    if (next_cap <= index->fds_capacity) die("too many safetensors files");
    int *grown = realloc(index->fds, (size_t)next_cap * sizeof *grown);
    if (!grown) die("out of memory for safetensors file descriptors");
    index->fds = grown;
    index->fds_capacity = next_cap;
  }
  index->fds[index->nfiles++] = fd;
}

// Parses a non-negative exact integer JSON number into uint64_t.
static uint64_t parse_u64_json(const Json *v, const char *path,
                               const char *what) {
  if (!v || v->type != J_NUM || !isfinite(v->num) || v->num < 0.0 ||
      v->num > MAX_EXACT_JSON_U64 || floor(v->num) != v->num)
    die("%s: invalid %s", path, what);
  return (uint64_t)v->num;
}

// Maps a safetensors dtype string to its internal code and byte width.
static uint64_t parse_dtype(const char *dt, const char *path, const char *name,
                            int *code) {
  if (!strcmp(dt, "BF16")) return *code = 'b', 2;
  if (!strcmp(dt, "F16")) return *code = 'h', 2;
  if (!strcmp(dt, "F32")) return *code = 'f', 4;
  if (!strcmp(dt, "F8_E4M3")) return *code = '8', 1;
  if (!strcmp(dt, "F8_E8M0")) return *code = 'e', 1;
  if (!strcmp(dt, "I8")) return *code = 'i', 1;
  if (!strcmp(dt, "U8")) return *code = 'u', 1;
  if (!strcmp(dt, "U32")) return *code = 'U', 4;
  if (!strcmp(dt, "I64")) return *code = 'l', 8;
  if (!strcmp(dt, "BOOL") || !strcmp(dt, "F8_E5M2")) return *code = '?', 1;
  if (!strcmp(dt, "I16") || !strcmp(dt, "U16")) return *code = '?', 2;
  if (!strcmp(dt, "I32")) return *code = '?', 4;
  if (!strcmp(dt, "F64") || !strcmp(dt, "U64")) return *code = '?', 8;
  die("%s: unsupported dtype %s for tensor %s", path, dt, name);
}

// Reads exact len bytes starting at offset off from fd, retrying EINTR.
static void pread_exact(int fd, void *dst, size_t len, uint64_t off,
                        const char *what) {
  uint8_t *p = dst;
  size_t done = 0;
  while (done < len) {
    ssize_t n = pread(fd, p + done, len - done, (off_t)(off + done));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) die("cannot read %s", what);
    done += (size_t)n;
  }
}

// A file's header: an 8-byte length, then that many bytes of JSON.
static Json *tensor_header(const char *path, int *fd, uint64_t *bytes,
                           uint64_t *file_size) {
  *fd = open(path, O_RDONLY);
  if (*fd < 0) die("cannot read %s", path);
  struct stat st;
  if (fstat(*fd, &st) != 0 || !S_ISREG(st.st_mode) ||
      st.st_size < (off_t)SAFETENSORS_PREFIX_BYTES)
    die("cannot read %s", path);
  *file_size = (uint64_t)st.st_size;
  pread_exact(*fd, bytes, SAFETENSORS_PREFIX_BYTES, 0, path);
  if (*bytes == 0 || *bytes > SAFETENSORS_MAX_HEADER_BYTES ||
      *bytes > *file_size - SAFETENSORS_PREFIX_BYTES)
    die("%s: invalid safetensors header length", path);
  char *text = xmalloc((size_t)*bytes + 1);
  pread_exact(*fd, text, (size_t)*bytes, SAFETENSORS_PREFIX_BYTES, path);
  text[*bytes] = '\0';
  Json *header = json_parse(text);
  free(text);
  if (header->type != J_OBJ)
    die("%s: safetensors header is not an object", path);
  fcntl(*fd, F_NOCACHE, 1);
  return header;
}

static TensorIndex *tensor_index(size_t count) {
  TensorIndex *index = xmalloc(sizeof *index);
  size_t slots = count ? count : 1;
  index->capacity = 1;
  while (index->capacity < 2 * slots) {
    if (__builtin_mul_overflow(index->capacity, (size_t)2, &index->capacity))
      die("safetensors tensor table overflow");
  }
  index->table = xmalloc(index->capacity * sizeof *index->table);
  index->fds_capacity = 4;
  index->fds = xmalloc((size_t)index->fds_capacity * sizeof *index->fds);
  return index;
}

// Records string entries from a header's __metadata__ object; an earlier file's
// value for the same key is kept.
static void index_metadata(TensorIndex *index, const Json *meta) {
  if (meta->type != J_OBJ) return;
  for (int i = 0; i < meta->n; i++) {
    const Json *entry = &meta->kid[i];
    if (entry->type != J_STR || !entry->key || !entry->s) continue;
    if (tensor_index_metadata(index, entry->key)) continue;
    if (index->metadata_count == index->metadata_capacity) {
      size_t next = index->metadata_capacity ? index->metadata_capacity * 2
                                             : METADATA_INITIAL_CAPACITY;
      Metadata *grown = realloc(index->metadata, next * sizeof *grown);
      if (!grown) die("out of memory for safetensors metadata");
      index->metadata = grown;
      index->metadata_capacity = next;
    }
    char *key = strdup(entry->key), *value = strdup(entry->s);
    if (!key || !value) die("out of memory for safetensors metadata");
    index->metadata[index->metadata_count++] = (Metadata){key, value};
  }
}

// Adds a file's tensors; a name that an earlier file gave keeps its tensor.
static void index_tensors(TensorIndex *index, Json *hdr, int fd, uint64_t n,
                          uint64_t file_size, const char *path) {
  push_fd(index, fd);
  uint64_t data_start = SAFETENSORS_PREFIX_BYTES + n;
  uint64_t data_bytes = file_size - data_start;
  for (int k = 0; k < hdr->n; k++) {
    Json *e = &hdr->kid[k];
    if (!e->key) die("%s: tensor entry missing name", path);
    if (!strcmp(e->key, "__metadata__")) {
      index_metadata(index, e);
      continue;
    }
    if (e->type != J_OBJ) die("%s: tensor %s is not an object", path, e->key);
    if ((index->count + 1) * 2 >= index->capacity) grow_table(index);
    Entry *en = slot(index, e->key);
    if (en->name) continue;
    const Json *dt_v = json_get(e, "dtype");
    const Json *sh = json_get(e, "shape");
    const Json *of = json_get(e, "data_offsets");
    if (!dt_v || dt_v->type != J_STR || !dt_v->s)
      die("%s: tensor %s missing dtype", path, e->key);
    if (!sh || sh->type != J_ARR)
      die("%s: tensor %s missing shape", path, e->key);
    if (!of || of->type != J_ARR || of->n != 2)
      die("%s: tensor %s invalid data_offsets", path, e->key);

    uint64_t start = parse_u64_json(&of->kid[0], path, "data_offsets[0]");
    uint64_t end = parse_u64_json(&of->kid[1], path, "data_offsets[1]");
    if (start > end || end > data_bytes)
      die("%s: tensor %s data_offsets out of range", path, e->key);

    int dtype_code = '?';
    uint64_t elem_bytes = parse_dtype(dt_v->s, path, e->key, &dtype_code);
    uint64_t elem_count = 1;
    Tensor t = {0};
    t.fd = fd;
    t.off = data_start + start;
    t.size = end - start;
    t.dtype = dtype_code;
    t.ndim = sh->n;
    for (int d = 0; d < sh->n; d++) {
      uint64_t dim = parse_u64_json(&sh->kid[d], path, "shape dimension");
      if (dim > (uint64_t)INT64_MAX)
        die("%s: tensor %s shape dimension too large", path, e->key);
      if (d < TENSOR_MAX_DIMS) t.shape[d] = (int64_t)dim;
      if (__builtin_mul_overflow(elem_count, dim, &elem_count))
        die("%s: tensor %s shape overflow", path, e->key);
    }
    uint64_t expected_bytes = 0;
    if (__builtin_mul_overflow(elem_count, elem_bytes, &expected_bytes) ||
        t.size != expected_bytes)
      die("%s: tensor %s size %llu does not match shape and dtype (%llu)", path,
          e->key, (unsigned long long)t.size,
          (unsigned long long)expected_bytes);

    en->name = strdup(e->key);
    if (!en->name) die("out of memory for tensor name");
    en->t = t;
    index->count++;
  }
  json_free(hdr);
}

TensorIndex *tensor_index_open_file(const char *path) {
  int fd;
  uint64_t bytes, file_size;
  Json *header = tensor_header(path, &fd, &bytes, &file_size);
  TensorIndex *index = tensor_index((size_t)header->n);
  index_tensors(index, header, fd, bytes, file_size, path);
  return index;
}

TensorIndex *tensor_index_open(const char *dir) {
  char path[SHARD_PATH_CAP];
  int pn = snprintf(path, sizeof path, "%s/model.safetensors.index.json", dir);
  if (pn < 0 || (size_t)pn >= sizeof path) die("checkpoint path too long");
  if (access(path, R_OK)) {
    pn = snprintf(path, sizeof path, "%s/model.safetensors", dir);
    if (pn < 0 || (size_t)pn >= sizeof path) die("checkpoint path too long");
    return tensor_index_open_file(path);
  }
  char *text = read_file(path, NULL);
  Json *root = json_parse(text);
  Json *map = root->type == J_OBJ ? json_get(root, "weight_map") : NULL;
  if (!map || map->type != J_OBJ) die("%s has no weight_map", path);
  TensorIndex *index = tensor_index((size_t)map->n);
  const char **done = xmalloc((size_t)(map->n ? map->n : 1) * sizeof *done);
  int files = 0;
  for (int i = 0; i < map->n; i++) {
    if (map->kid[i].type != J_STR || !map->kid[i].s)
      die("%s has non-string weight_map entry", path);
    const char *file = map->kid[i].s;
    int seen = 0;
    for (int j = 0; j < files; j++) seen |= !strcmp(done[j], file);
    if (seen) continue;
    done[files++] = file;
    pn = snprintf(path, sizeof path, "%s/%s", dir, file);
    if (pn < 0 || (size_t)pn >= sizeof path) die("shard path too long");
    int fd;
    uint64_t bytes, file_size;
    Json *header = tensor_header(path, &fd, &bytes, &file_size);
    index_tensors(index, header, fd, bytes, file_size, path);
  }
  json_free(root);
  free(text);
  free(done);
  return index;
}

void tensor_read_exact(Tensor tensor, void *dst, size_t expected_bytes) {
  if (tensor.size != (uint64_t)expected_bytes)
    die("tensor byte count %llu does not match expected %zu",
        (unsigned long long)tensor.size, expected_bytes);
  if (expected_bytes > 0)
    pread_exact(tensor.fd, dst, expected_bytes, tensor.off, "tensor bytes");
}

void tensor_read_into(Tensor tensor, void *dst, size_t capacity) {
  if (tensor.size > (uint64_t)capacity)
    die("tensor byte count %llu exceeds buffer capacity %zu",
        (unsigned long long)tensor.size, capacity);
  if (tensor.size > 0)
    pread_exact(tensor.fd, dst, (size_t)tensor.size, tensor.off,
                "tensor bytes");
}

void tensor_index_close(TensorIndex *index) {
  if (!index) return;
  for (size_t i = 0; i < index->capacity; i++)
    free((char *)index->table[i].name);
  for (size_t i = 0; i < index->metadata_count; i++) {
    free(index->metadata[i].key);
    free(index->metadata[i].value);
  }
  for (int i = 0; i < index->nfiles; i++) close(index->fds[i]);
  free(index->metadata), free(index->table), free(index->fds), free(index);
}

const char *tensor_index_metadata(const TensorIndex *index, const char *key) {
  for (size_t i = 0; i < index->metadata_count; i++)
    if (!strcmp(index->metadata[i].key, key)) return index->metadata[i].value;
  return NULL;
}

Tensor tensor_index_get(const TensorIndex *index, const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  Entry *e = slot(index, name);
  if (!e->name) die("checkpoint has no tensor %s", name);
  return e->t;
}

int tensor_index_has(const TensorIndex *index, const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  return slot(index, name)->name != 0;
}
