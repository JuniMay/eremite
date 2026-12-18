# Qwen4-35B-A3B performance

Measured December 18, 2026 on Qwen4-35B-A3B-FP8 with BF16 key/value
(KV) storage. Both long prompts retained [snapshots at token 8,192](#snapshot-handling)
with drafting enabled at 8 GiB.

Each row covers one request. Plain disables drafting and lookup.
Draft allows up to five proposed tokens with lookup off.
Draft + lookup also allows up to 15 tokens copied from earlier context.

**Decode mean** covers the whole decode, including reasoning. **5 s high**
is the fastest [sampled interval](deepseek-v4.1-flash.md#five-second-samples) of about five seconds
within that request. A dash means no full interval was available.

The [model memory budget](../server.md#memory) sets an upper limit.
Actual use depends on the workload and available RAM.

We sampled model commitments and the server process footprint about
twice a second. The footprint includes server overhead. Medians cover
decode, including the expert slot count. Peaks cover the entire request.

Draft and lookup counts show **accepted / offered** tokens.
[Expert reads](../server.md#throughput) cover target decoding and
verification. They exclude prefill, draft
preparation and embedding reads.

| Workload | Prompt (tokens) | Reused (tokens) | Generated (tokens) | Reasoning (tokens) | End |
| --- | ---: | ---: | ---: | ---: | --- |
| Rust KV implementation | 9,805 | 0 | 4,096 | 4,096 | Limit |
| ICQ question | 642 | 0 | 332 | 58 | Natural stop |
| Python completion | 8,591 | 0 | 4,096 | 4,096 | Limit |

The worker counts the closing reasoning marker when present. The Rust
task asks for a copy-on-write KV cache. The Python task asks for 56 missing
lines in a quantization module. Only the ICQ question produced answer text.

## 40 GiB model budget

| Workload | Mode | Prefill (tokens/s) | Decode mean (tokens/s) | 5 s high (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| Rust KV implementation | Plain | 997.34 | 43.33 | 43.66 |
|  | Draft | 874.66 | 59.43 | 71.59 |
|  | Draft + lookup | 910.08 | 59.28 | 71.23 |
| ICQ question | Plain | 1171.81 | 44.65 | 44.48 |
|  | Draft | 1172.50 | 63.82 | — |
|  | Draft + lookup | 1188.95 | 64.79 | — |
| Python completion | Plain | 1255.69 | 43.16 | 43.64 |
|  | Draft | 1236.05 | 63.04 | 70.26 |
|  | Draft + lookup | 1125.68 | 77.06 | 102.39 |

| Workload | Mode | Model median (GiB) | Model peak (GiB) | Process peak (GiB) | Expert slots | Draft (tokens) | Lookup (tokens) | Expert reads (MB/token) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust KV implementation | Plain | 36.257 | 36.465 | 38.33 | 10,240 | Off | Off | 0.0124 |
|  | Draft | 37.154 | 37.335 | 39.36 | 10,240 | 1,820 / 2,794 | Off | 0.0070 |
|  | Draft + lookup | 37.169 | 37.335 | 40.54 | 10,240 | 1,768 / 2,770 | 87 / 300 | 0.0139 |
| ICQ question | Plain | 36.378 | 36.607 | 39.60 | 10,240 | Off | Off | 0.0095 |
|  | Draft | 37.281 | 37.486 | 39.99 | 10,240 | 172 / 271 | Off | 0.0095 |
|  | Draft + lookup | 37.296 | 37.486 | 40.54 | 10,240 | 162 / 247 | 6 / 15 | 0.0095 |
| Python completion | Plain | 36.710 | 36.900 | 40.95 | 10,240 | Off | Off | 0.0023 |
|  | Draft | 37.634 | 37.796 | 40.90 | 10,240 | 1,974 / 2,733 | Off | 0.0023 |
|  | Draft + lookup | 37.655 | 37.796 | 40.75 | 10,240 | 1,200 / 1,751 | 1,288 / 2,115 | 0.0015 |

## 20 GiB model budget

| Workload | Mode | Prefill (tokens/s) | Decode mean (tokens/s) | 5 s high (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| Rust KV implementation | Plain | 381.91 | 35.48 | 40.49 |
|  | Draft | 307.08 | 43.22 | 48.31 |
|  | Draft + lookup | 321.34 | 44.36 | 48.27 |
| ICQ question | Plain | 321.41 | 32.94 | 34.52 |
|  | Draft | 310.60 | 38.50 | 42.01 |
|  | Draft + lookup | 303.66 | 38.26 | 41.92 |
| Python completion | Plain | 410.46 | 31.51 | 36.97 |
|  | Draft | 367.77 | 34.86 | 42.95 |
|  | Draft + lookup | 390.70 | 36.48 | 56.93 |

| Workload | Mode | Model median (GiB) | Model peak (GiB) | Process peak (GiB) | Expert slots | Draft (tokens) | Lookup (tokens) | Expert reads (MB/token) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust KV implementation | Plain | 19.998 | 20.000 | 20.31 | 4,805 | Off | Off | 95.5 |
|  | Draft | 19.999 | 20.000 | 20.31 | 4,506 | 1,931 / 3,391 | Off | 127.6 |
|  | Draft + lookup | 19.999 | 20.000 | 20.29 | 4,499 | 1,802 / 2,880 | 85 / 285 | 125.8 |
| ICQ question | Plain | 19.998 | 20.000 | 20.24 | 4,763 | Off | Off | 151.0 |
|  | Draft | 19.998 | 19.999 | 20.26 | 4,461 | 156 / 207 | Off | 206.6 |
|  | Draft + lookup | 19.997 | 19.999 | 20.27 | 4,456 | 158 / 221 | 6 / 15 | 212.2 |
| Python completion | Plain | 19.998 | 20.000 | 20.24 | 4,652 | Off | Off | 181.6 |
|  | Draft | 19.998 | 20.000 | 20.26 | 4,343 | 2,006 / 2,889 | Off | 224.2 |
|  | Draft + lookup | 19.998 | 20.000 | 20.27 | 4,336 | 1,233 / 2,139 | 1,289 / 2,084 | 227.2 |

## 8 GiB model budget

| Workload | Mode | Prefill (tokens/s) | Decode mean (tokens/s) | 5 s high (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| Rust KV implementation | Plain | 221.39 | 13.54 | 16.96 |
|  | Draft | 241.32 | 12.01 | 16.12 |
|  | Draft + lookup | 241.24 | 11.89 | 15.12 |
| ICQ question | Plain | 192.11 | 12.08 | 13.12 |
|  | Draft | 188.99 | 11.79 | 13.54 |
|  | Draft + lookup | 140.35 | 11.43 | 13.18 |
| Python completion | Plain | 234.91 | 11.32 | 13.41 |
|  | Draft | 240.74 | 10.84 | 13.58 |
|  | Draft + lookup | 205.78 | 12.05 | 22.74 |

| Workload | Mode | Model median (GiB) | Model peak (GiB) | Process peak (GiB) | Expert slots | Draft (tokens) | Lookup (tokens) | Expert reads (MB/token) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust KV implementation | Plain | 7.999 | 8.000 | 8.28 | 791 | Off | Off | 782.7 |
|  | Draft | 7.999 | 8.000 | 8.29 | 491 | 1,603 / 2,390 | Off | 913.8 |
|  | Draft + lookup | 7.998 | 8.000 | 8.29 | 486 | 1,475 / 2,209 | 85 / 285 | 948.9 |
| ICQ question | Plain | 7.999 | 8.000 | 8.24 | 751 | Off | Off | 954.9 |
|  | Draft | 7.999 | 7.999 | 8.26 | 449 | 157 / 212 | Off | 999.0 |
|  | Draft + lookup | 7.999 | 7.999 | 8.23 | 444 | 156 / 212 | 6 / 15 | 978.3 |
| Python completion | Plain | 7.999 | 8.000 | 8.23 | 640 | Off | Off | 990.2 |
|  | Draft | 7.998 | 8.000 | 8.26 | 331 | 1,706 / 2,239 | Off | 1054.5 |
|  | Draft + lookup | 7.999 | 8.000 | 8.23 | 326 | 1,071 / 1,453 | 1,296 / 2,174 | 956.3 |

### Snapshot handling

With drafting enabled, a periodic [snapshot](../../core/src/model/qwen4/state.rs)
needs 61.59 MiB. [Qwen4](../../core/src/model/qwen4/mod.rs) releases the
completed prompt chunk’s expert reservation before taking the snapshot.
A single pass can reuse one layer’s slots because it releases that layer
before acquiring the next. Concurrent passes keep the larger reservation.
The [HTTP regression test](../../server/tests/prefix_fork.rs) checks
snapshot reuse and prompt chunking within 8 GiB.

## Setup

Use Qwen4-35B-A3B-FP8 with a 32,768-token context, BF16 key/value
storage (`"fp8_kv": false`) and its native `high` reasoning effort. The
[Qwen4 renderer](../../server/src/chat/qwen4.rs) supplies the system
message. Use the [same Mac](deepseek-v4.1-flash.md#setup),
[prompts](deepseek-v4.1-flash.md#prompt-selection) and
[server timing method](deepseek-v4.1-flash.md#method) as DeepSeek,
including the explicit `top_k` of 0. Eremite measures the local Rust
task and two prompts from NVIDIA SPEED-Bench with its own harness.

### Memory limits

The [engine](../../core/src/model/qwen4/mod.rs) streams the n-gram
embedding table from SSD. Its 128 tensors total 19.07 GiB. The rest
of the checkpoint contains 36.95 GiB of tensors. The server also needs
space for the workspace and session state.

**40 GiB** left room for all 10,240 expert slots. **20 GiB** halves the
total budget. Weights, workspace and session state still use memory, so
fewer than half the expert slots remain. The **8 GiB** stress test uses
the same Mac and server with a lower model limit.

Each mode started with a fresh server and ran Rust, ICQ and Python in
that order. The memory guard stayed on with a 2 GiB system reserve.
The server saved snapshots every 8,192 tokens with disk state off.

We repeated plain decoding at 8 and 20 GiB after fixing the
[allocator](../../core/src/memory.rs) to count each new workspace buffer
before processing deferred GPU releases. The other rows come from the
earlier sweep.

Separate diagnostics tracked every allocation during those six requests.
All stayed within budget, including after rounding each Metal buffer up
to a whole memory page. Python’s peak commitment was 5,984 bytes below
each limit. The tables round both peaks to the full budget. The timed
runs had no diagnostic counters.

## Correctness and limits

For each prompt, the generated token count, finish reason and separate
SHA-256 hashes of reasoning and answer bytes matched across modes and
budgets. The programming tasks had empty answer streams, so these
results cannot establish code quality.
