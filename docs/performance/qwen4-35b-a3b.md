# Qwen4-35B-A3B performance

Measured December 17, 2026. Each row covers one request. Rates are in
tokens/s. Plain disables both features. Draft allows up to five proposals
with lookup off. Draft + lookup also allows up to 15 copied tokens.
See the [8 GiB failures](#8-gib-limit).

**Decode mean** covers the full decode, including reasoning. **Sampled
high** estimates the fastest [recorded interval](deepseek-v4.1-flash.md#method)
of about 40 seconds for that request. A dash means there were fewer
than two intervals or the request never reached decode.

Model memory and expert slots are medians during decode. Peak process
memory is the highest sample during the request. Draft and lookup show
**accepted / offered** tokens. [Expert MB/token](../server.md#throughput)
counts target decode and verification reads. It excludes the n-gram
table. A full slot count can still include slots awaiting their first read.

## Implement copy-on-write KV pages in Rust

9,805 prompt tokens with no reuse. The request reached the
4,096-token limit during reasoning and returned no answer text.

| Budget (GiB) | Mode | Prefill | Decode mean | Sampled high | Intervals |
| ---: | --- | ---: | ---: | ---: | ---: |
| 40 | Plain | 812.67 | 40.91 | 41.2 | 2 |
| 40 | Draft | 792.27 | 57.98 | — | 1 |
| 40 | Draft + lookup | 977.22 | 55.34 | — | 1 |
| 20 | Plain | 385.20 | 36.04 | 37.7 | 2 |
| 20 | Draft | 351.98 | 43.34 | — | 1 |
| 20 | Draft + lookup | 368.92 | 43.91 | — | 1 |
| 8 | Plain | 247.29 | 14.01 | 14.5 | 6 |
| 8 | Draft | Failed | — | — | — |
| 8 | Draft + lookup | Failed | — | — | — |

| Budget (GiB) | Mode | Model (GiB) | Peak process (GiB) | Slots | Draft | Lookup | Expert MB/token |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | Plain | 36.257 | 39.20 | 10,240 | Off | Off | 0.0077 |
| 40 | Draft | 37.154 | 39.23 | 10,240 | 1,845 / 2,867 | Off | 0.0054 |
| 40 | Draft + lookup | 37.169 | 39.72 | 10,240 | 1,782 / 2,834 | 92 / 285 | 0.0062 |
| 20 | Plain | 19.998 | 20.31 | 4,804.5 | Off | Off | 92.8 |
| 20 | Draft | 19.999 | 20.30 | 4,504 | 1,823 / 2,862 | Off | 124.6 |
| 20 | Draft + lookup | 19.999 | 20.29 | 4,499 | 1,753 / 2,729 | 85 / 285 | 126.2 |
| 8 | Plain | 7.999 | 8.31 | 791 | Off | Off | 776.1 |

## Explain ICQ’s role in instant messaging

642 prompt tokens with no reuse. The reply stopped naturally at 332
generated tokens. The worker counted 58 reasoning tokens, including
the closing marker.

| Budget (GiB) | Mode | Prefill | Decode mean | Sampled high | Intervals |
| ---: | --- | ---: | ---: | ---: | ---: |
| 40 | Plain | 1150.07 | 44.10 | — | 0 |
| 40 | Draft | 1134.68 | 64.58 | — | 0 |
| 40 | Draft + lookup | 1074.03 | 59.97 | — | 0 |
| 20 | Plain | 322.86 | 34.23 | — | 0 |
| 20 | Draft | 305.52 | 38.08 | — | 0 |
| 20 | Draft + lookup | 307.46 | 37.96 | — | 0 |
| 8 | Plain | 191.44 | 12.06 | — | 0 |
| 8 | Draft | Not run | — | — | — |
| 8 | Draft + lookup | Not run | — | — | — |

| Budget (GiB) | Mode | Model (GiB) | Peak process (GiB) | Slots | Draft | Lookup | Expert MB/token |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | Plain | 36.378 | 40.35 | 10,240 | Off | Off | 0.0095 |
| 40 | Draft | 37.281 | 40.11 | 10,240 | 172 / 267 | Off | 0.0095 |
| 40 | Draft + lookup | 37.296 | 40.52 | 10,240 | 154 / 226 | 6 / 15 | 0.0095 |
| 20 | Plain | 19.998 | 20.25 | 4,763 | Off | Off | 145.8 |
| 20 | Draft | 19.998 | 20.26 | 4,461 | 156 / 205 | Off | 209.4 |
| 20 | Draft + lookup | 19.997 | 20.26 | 4,456 | 150 / 203 | 6 / 15 | 211.7 |
| 8 | Plain | 7.999 | 8.23 | 751 | Off | Off | 956.2 |

## Complete a Python quantization module

8,591 prompt tokens with no reuse. The request reached the
4,096-token limit during reasoning and returned no answer text.
At 20 GiB draft alone reduced prefill speed by 10.73% relative to plain.

| Budget (GiB) | Mode | Prefill | Decode mean | Sampled high | Intervals |
| ---: | --- | ---: | ---: | ---: | ---: |
| 40 | Plain | 1030.84 | 41.90 | 43.3 | 2 |
| 40 | Draft | 925.44 | 59.14 | — | 1 |
| 40 | Draft + lookup | 989.93 | 70.06 | — | 1 |
| 20 | Plain | 413.04 | 30.41 | 31.7 | 2 |
| 20 | Draft | 368.73 | 36.38 | — | 1 |
| 20 | Draft + lookup | 392.68 | 41.69 | — | 1 |
| 8 | Plain | 235.10 | 11.17 | 12.3 | 8 |
| 8 | Draft | Not run | — | — | — |
| 8 | Draft + lookup | Not run | — | — | — |

| Budget (GiB) | Mode | Model (GiB) | Peak process (GiB) | Slots | Draft | Lookup | Expert MB/token |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | Plain | 36.710 | 41.45 | 10,240 | Off | Off | 0.0023 |
| 40 | Draft | 37.634 | 40.93 | 10,240 | 1,969 / 2,738 | Off | 0.0015 |
| 40 | Draft + lookup | 37.655 | 40.74 | 10,240 | 1,210 / 1,758 | 1,278 / 2,115 | 0.0015 |
| 20 | Plain | 19.998 | 20.24 | 4,652 | Off | Off | 184.8 |
| 20 | Draft | 19.998 | 20.27 | 4,343 | 1,993 / 2,804 | Off | 216.3 |
| 20 | Draft + lookup | 19.998 | 20.27 | 4,338 | 1,148 / 1,668 | 1,283 / 2,140 | 203.1 |
| 8 | Plain | 7.999 | 8.23 | 640 | Off | Off | 982.7 |

## 8 GiB limit

Both speculative servers exited with status 1 on the first prefill,
before generating a token. The ICQ and Python requests never started
in either process. Neither failed launch contributes a rate.

With lookup enabled, the last sample showed 8,000 prefilled rows and
192 in progress. The server could not allocate 64,580,784 bytes of
state. That exactly matches the [Qwen4 snapshot payload](../../core/src/model/qwen4/state.rs)
with drafting at the [first periodic snapshot](../../server/src/worker.rs).
The draft-only run exited during the same prefill. Its exact cause
is unconfirmed. Neither launch saw new macOS compression or swap-outs.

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

At 40 and 8 GiB the order was plain, draft only, then draft with lookup.
The 20 GiB runs reversed that order. Each mode started with a fresh
server. The 2 GiB system reserve and memory guard stayed enabled. Disk
state was off. Periodic in-memory snapshots remained at the 8,192-token
default.

## Correctness and limits

For each prompt, completed requests matched across modes and budgets
on generated token count, finish reason and separate SHA-256 hashes of
reasoning and answer bytes. The programming tasks had empty answer
streams, so these results cannot establish code quality. There was
one observation per completed setting.
