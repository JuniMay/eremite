#include "check.h"
#include "base/error.h"
#include "engine/safetensors.h"
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

// Tests the tensor index on checkpoints that the test writes: one
// model.safetensors, and shards that an index file names. Also tests that
// closing one index leaves another's tensors readable.

// Writes a safetensors file: the header's length, the header, then data.
static void write_file(const char *dir, const char *name, const char *header,
                       const void *data, size_t bytes) {
  char path[256];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  uint64_t length = strlen(header);
  if (fd < 0 || write(fd, &length, 8) != 8 ||
      write(fd, header, length) != (ssize_t)length ||
      write(fd, data, bytes) != (ssize_t)bytes)
    die("cannot write %s", path);
  close(fd);
}

static void remove_files(const char *dir, const char *const *names, int count) {
  char path[256];
  for (int i = 0; i < count; i++)
    snprintf(path, sizeof path, "%s/%s", dir, names[i]), unlink(path);
}

// Runs fn(arg) in a child process and checks that it exits with status 1
// (a clean die(), not a signal crash or success).
static void check_dies(void (*fn)(const char *), const char *arg,
                       const char *message) {
  fflush(stdout);
  pid_t child = fork();
  if (!child) {
    fn(arg);
    _exit(0);
  }
  int status = 0;
  check(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) &&
            WEXITSTATUS(status) == 1,
        message);
}

static void open_file_for_test(const char *path) {
  TensorIndex *idx = tensor_index_open_file(path);
  tensor_index_close(idx);
}

static void open_dir_for_test(const char *dir) {
  TensorIndex *idx = tensor_index_open(dir);
  tensor_index_close(idx);
}

int main(void) {
  char dir[] = "/tmp/eremite-safetensors-XXXXXX";
  if (!mkdtemp(dir)) return 1;
  char path[256];
  const char single[] =
      "{\"__metadata__\":{\"format\":\"pt\"},"
      "\"a\":{\"dtype\":\"BF16\",\"shape\":[2,3],\"data_offsets\":[0,12]},"
      "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[12,28]}}";
  uint8_t data[28];
  for (int i = 0; i < 28; i++) data[i] = (uint8_t)(i * 7);
  write_file(dir, "model.safetensors", single, data, sizeof data);
  TensorIndex *index = tensor_index_open(dir);
  Tensor a = tensor_index_get(index, "a"),
         b = tensor_index_get(index, "%s", "b");
  uint64_t start = 8 + strlen(single);
  check(a.dtype == 'b' && a.ndim == 2 && a.shape[0] == 2 && a.shape[1] == 3 &&
            a.off == start && a.size == 12,
        "a tensor's type, shape and bytes come from the header");
  check(b.dtype == 'f' && b.ndim == 1 && b.off == start + 12 && b.size == 16,
        "the next tensor's bytes follow");
  check(tensor_index_has(index, "a") && !tensor_index_has(index, "c"),
        "the index has the header's tensors and no others");
  const char *format = tensor_index_metadata(index, "format");
  check(format && !strcmp(format, "pt") &&
            !tensor_index_metadata(index, "missing"),
        "header metadata strings are read by key");
  uint8_t read_back[16];
  tensor_read_exact(b, read_back, sizeof read_back);
  check(!memcmp(read_back, data + 12, 16),
        "tensor_read_exact reads the tensor's bytes into a matching buffer");
  uint8_t padded[20];
  memset(padded, 0xAA, sizeof padded);
  tensor_read_into(b, padded, sizeof padded);
  check(!memcmp(padded, data + 12, 16) && padded[16] == 0xAA,
        "tensor_read_into reads into a larger buffer without overflowing");
  fflush(stdout);
  pid_t cap_child = fork();
  if (!cap_child) {
    uint8_t small[4];
    tensor_read_exact(b, small, sizeof small);
    _exit(0);
  }
  int cap_status = 0;
  check(cap_child > 0 && waitpid(cap_child, &cap_status, 0) == cap_child &&
            WIFEXITED(cap_status) && WEXITSTATUS(cap_status) == 1,
        "tensor_read_exact rejects a destination smaller than the tensor");
  fflush(stdout);
  cap_child = fork();
  if (!cap_child) {
    uint8_t small[4];
    tensor_read_into(b, small, sizeof small);
    _exit(0);
  }
  cap_status = 0;
  check(cap_child > 0 && waitpid(cap_child, &cap_status, 0) == cap_child &&
            WIFEXITED(cap_status) && WEXITSTATUS(cap_status) == 1,
        "tensor_read_into rejects a destination smaller than the tensor");

  // A standalone file opened by path, with an F16 5D tensor and JSON metadata.
  const char standalone[] =
      "{\"__metadata__\":{\"config\":\"{\\\"steps\\\":6}\"},"
      "\"conv\":{\"dtype\":\"F16\",\"shape\":[2,1,1,2,3],"
      "\"data_offsets\":[0,24]}}";
  write_file(dir, "weights.safetensors", standalone, data, 24);
  snprintf(path, sizeof path, "%s/weights.safetensors", dir);
  TensorIndex *direct = tensor_index_open_file(path);
  Tensor conv = tensor_index_get(direct, "conv");
  check(conv.dtype == 'h' && conv.ndim == 5 && conv.shape[0] == 2 &&
            conv.shape[1] == 1 && conv.shape[2] == 1 && conv.shape[3] == 2 &&
            conv.shape[4] == 3 && conv.size == 24,
        "a single file opens by path with F16 dtype and five dimensions");
  const char *config = tensor_index_metadata(direct, "config");
  check(config && !strcmp(config, "{\"steps\":6}"),
        "a single file exposes its header metadata");
  tensor_index_close(direct);

  // A sharded checkpoint, opened while the first stays open.
  char sharded[256];
  snprintf(sharded, sizeof sharded, "%s/sharded", dir);
  if (mkdir(sharded, 0755)) return 1;
  const char *index_json = "{\"metadata\":{},\"weight_map\":{\"x\":\"one."
                           "safetensors\",\"y\":\"two.safetensors\","
                           "\"z\":\"one.safetensors\"}}";
  snprintf(path, sizeof path, "%s/model.safetensors.index.json", sharded);
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0 ||
      write(fd, index_json, strlen(index_json)) != (ssize_t)strlen(index_json))
    return 1;
  close(fd);
  write_file(sharded, "one.safetensors",
             "{\"x\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},"
             "\"z\":{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[4,12]}}",
             data, 12);
  write_file(sharded, "two.safetensors",
             "{\"y\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
             data, 8);
  TensorIndex *shards = tensor_index_open(sharded);
  Tensor x = tensor_index_get(shards, "x"), y = tensor_index_get(shards, "y"),
         z = tensor_index_get(shards, "z");
  check(x.dtype == 'u' && z.dtype == 'l' && y.dtype == 'U' && x.fd == z.fd &&
            x.fd != y.fd,
        "the shards' tensors come from the files the index names");
  check(!tensor_index_has(shards, "a") && !tensor_index_has(index, "x"),
        "two open indexes keep their own tensors");
  tensor_index_close(shards);
  Tensor again = tensor_index_get(index, "b");
  check(again.fd == b.fd && again.off == b.off &&
            pread(again.fd, read_back, 16, (off_t)again.off) == 16 &&
            !memcmp(read_back, data + 12, 16),
        "closing one index leaves the other's tensors readable");

  fflush(stdout);
  pid_t child = fork();
  if (!child) tensor_index_get(index, "missing"), _exit(0);
  int status = 0;
  check(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) &&
            WEXITSTATUS(status) == 1,
        "asking for a missing tensor ends the program");
  tensor_index_close(index);

  // Corrupt safetensors files must be rejected cleanly with exit status 1.
  write_file(
      dir, "bad_oob.safetensors",
      "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}", data,
      8);
  snprintf(path, sizeof path, "%s/bad_oob.safetensors", dir);
  check_dies(open_file_for_test, path,
             "tensor data_offsets past end of file are rejected");

  write_file(dir, "bad_rev.safetensors",
             "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,4]}}",
             data, 16);
  snprintf(path, sizeof path, "%s/bad_rev.safetensors", dir);
  check_dies(open_file_for_test, path, "reversed data_offsets are rejected");

  write_file(
      dir, "bad_shape.safetensors",
      "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,16]}}", data,
      16);
  snprintf(path, sizeof path, "%s/bad_shape.safetensors", dir);
  check_dies(open_file_for_test, path,
             "tensor byte count disagreeing with dtype and shape is rejected");

  write_file(
      dir, "bad_neg_dim.safetensors",
      "{\"a\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}", data,
      4);
  snprintf(path, sizeof path, "%s/bad_neg_dim.safetensors", dir);
  check_dies(open_file_for_test, path, "negative tensor shape dim is rejected");

  write_file(dir, "bad_fields.safetensors", "{\"a\":{\"dtype\":\"F32\"}}", data,
             4);
  snprintf(path, sizeof path, "%s/bad_fields.safetensors", dir);
  check_dies(open_file_for_test, path,
             "tensor entry missing shape or data_offsets dies cleanly");

  // Header length larger than the actual file (including UINT64_MAX wrap) must
  // fail cleanly before allocating.
  snprintf(path, sizeof path, "%s/bad_hdr_len.safetensors", dir);
  fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  uint64_t huge_hdr = UINT64_MAX;
  if (fd < 0 || write(fd, &huge_hdr, 8) != 8) return 1;
  close(fd);
  check_dies(open_file_for_test, path,
             "oversized header length prefix is rejected");

  // A sharded index whose weight_map lists fewer names than a shard's header
  // must grow the hash table cleanly instead of looping forever.
  char extra_shard[256];
  snprintf(extra_shard, sizeof extra_shard, "%s/extra_shard", dir);
  if (mkdir(extra_shard, 0755)) return 1;
  snprintf(path, sizeof path, "%s/model.safetensors.index.json", extra_shard);
  const char *small_map = "{\"weight_map\":{\"a\":\"s.safetensors\"}}";
  fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0 ||
      write(fd, small_map, strlen(small_map)) != (ssize_t)strlen(small_map))
    return 1;
  close(fd);
  write_file(extra_shard, "s.safetensors",
             "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},"
             "\"b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]},"
             "\"c\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[2,3]},"
             "\"d\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[3,4]}}",
             data, 4);
  // Also test open_dir_for_test in a child with alarm so an infinite loop fails
  // quickly rather than hanging the suite.
  fflush(stdout);
  child = fork();
  if (!child) {
    alarm(3);
    open_dir_for_test(extra_shard);
    _exit(0);
  }
  status = 0;
  check(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) &&
            WEXITSTATUS(status) == 0,
        "shard with more tensors than weight_map grows table cleanly");

  remove_files(
      extra_shard,
      (const char *const[]){"model.safetensors.index.json", "s.safetensors"},
      2);
  rmdir(extra_shard);
  remove_files(sharded,
               (const char *const[]){"model.safetensors.index.json",
                                     "one.safetensors", "two.safetensors"},
               3);
  rmdir(sharded);
  remove_files(dir,
               (const char *const[]){
                   "model.safetensors", "weights.safetensors",
                   "bad_oob.safetensors", "bad_rev.safetensors",
                   "bad_shape.safetensors", "bad_neg_dim.safetensors",
                   "bad_fields.safetensors", "bad_hdr_len.safetensors"},
               8);
  rmdir(dir);
  return failures != 0;
}
