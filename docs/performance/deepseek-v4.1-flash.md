# DeepSeek V4.1 Flash performance

Measured December 17, 2026. Each row describes one request. Rates are in
tokens/s. Plain disables both features. Draft allows up to five proposals
with lookup off. Draft + lookup also allows up to 15 copied tokens.

**Decode mean** covers the entire decode, including reasoning.
**Sampled high** estimates the fastest recorded interval of about
40 seconds within that request. A dash means fewer than two intervals
were available. Brief peaks can go unobserved. See the [method](#method).

Model memory and expert slots are medians during decode. Peak process
memory is the highest sample during the request. Draft and lookup show
**accepted / offered** tokens for that request. [Expert MB/token](../server.md#throughput)
counts target decode and verification reads, excluding prefill and
draft preparation. These counts measure requested expert payloads.

## Implement copy-on-write KV pages in Rust

9,670 prompt tokens with no reuse. The request reached the
4,096-token limit during reasoning and returned no answer text.

| Budget (GiB) | Mode | Prefill | Decode mean | Sampled high | Intervals |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100 | Plain | 392.41 | 19.91 | 21.3 | 4 |
| 100 | Draft | 382.37 | 20.03 | 20.7 | 4 |
| 100 | Draft + lookup | 385.71 | 20.68 | 21.3 | 4 |
| 80 | Plain | 320.09 | 17.19 | 17.7 | 5 |
| 80 | Draft | 359.73 | 17.84 | 18.6 | 5 |
| 80 | Draft + lookup | 367.81 | 18.26 | 19.1 | 4 |

| Budget (GiB) | Mode | Model (GiB) | Peak process (GiB) | Slots | Draft | Lookup | Expert MB/token |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Plain | 99.997 | 101.68 | 5,360 | Off | Off | 214.6 |
| 100 | Draft | 99.991 | 100.86 | 5,103 | 1,741 / 2,253 | Off | 252.0 |
| 100 | Draft + lookup | 99.991 | 100.88 | 5,100 | 1,728 / 2,213 | 2 / 4 | 251.2 |
| 80 | Plain | 79.987 | 81.76 | 4,148 | Off | Off | 339.1 |
| 80 | Draft | 79.997 | 80.85 | 3,891 | 1,620 / 2,019 | Off | 392.6 |
| 80 | Draft + lookup | 79.998 | 80.86 | 3,889 | 1,573 / 1,937 | 2 / 4 | 390.8 |

## Explain ICQ’s role in instant messaging

642 prompt tokens including 28 reused. The reply stopped naturally at
322 generated tokens, including 242 reasoning tokens reported by the API.
At 80 GiB draft alone reduced decode speed by 2.56% relative to plain.

| Budget (GiB) | Mode | Prefill | Decode mean | Sampled high | Intervals |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100 | Plain | 72.82 | 14.86 | — | 0 |
| 100 | Draft | 70.33 | 16.09 | — | 0 |
| 100 | Draft + lookup | 70.91 | 16.57 | — | 0 |
| 80 | Plain | 62.68 | 12.25 | — | 0 |
| 80 | Draft | 62.02 | 11.94 | — | 0 |
| 80 | Draft + lookup | 62.11 | 13.85 | — | 0 |

| Budget (GiB) | Mode | Model (GiB) | Peak process (GiB) | Slots | Draft | Lookup | Expert MB/token |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Plain | 99.989 | 101.68 | 5,359 | Off | Off | 525.3 |
| 100 | Draft | 100.000 | 100.86 | 5,075 | 201 / 285 | Off | 619.0 |
| 100 | Draft + lookup | 99.984 | 100.88 | 5,072 | 193 / 270 | 7 / 16 | 625.3 |
| 80 | Plain | 79.995 | 81.76 | 4,148 | Off | Off | 698.3 |
| 80 | Draft | 79.989 | 80.85 | 3,863 | 199 / 274 | Off | 814.0 |
| 80 | Draft + lookup | 79.990 | 80.86 | 3,861 | 191 / 261 | 7 / 16 | 825.4 |

## Complete a Python quantization module

8,611 prompt tokens including 28 reused. The request reached the
4,096-token limit during reasoning and returned no answer text.
At 100 GiB draft alone reduced prefill speed by 14.74% relative to plain.

| Budget (GiB) | Mode | Prefill | Decode mean | Sampled high | Intervals |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100 | Plain | 448.51 | 17.61 | 18.4 | 4 |
| 100 | Draft | 382.39 | 20.89 | 21.7 | 4 |
| 100 | Draft + lookup | 429.54 | 19.65 | 20.2 | 4 |
| 80 | Plain | 349.19 | 14.98 | 16.3 | 5 |
| 80 | Draft | 334.03 | 16.76 | 18.2 | 5 |
| 80 | Draft + lookup | 383.35 | 16.81 | 17.4 | 5 |

| Budget (GiB) | Mode | Model (GiB) | Peak process (GiB) | Slots | Draft | Lookup | Expert MB/token |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Plain | 99.993 | 101.02 | 5,358 | Off | Off | 306.0 |
| 100 | Draft | 99.987 | 100.86 | 5,055 | 2,546 / 3,055 | Off | 365.2 |
| 100 | Draft + lookup | 99.989 | 100.87 | 5,055 | 1,943 / 2,389 | 581 / 776 | 373.4 |
| 80 | Plain | 79.998 | 81.02 | 4,147 | Off | Off | 467.9 |
| 80 | Draft | 79.994 | 80.49 | 3,842 | 2,469 / 2,868 | Off | 557.9 |
| 80 | Draft + lookup | 79.995 | 80.74 | 3,843 | 1,868 / 2,223 | 581 / 782 | 573.9 |

## Setup

The [16-inch MacBook Pro](https://support.apple.com/en-us/126319)
(`Mac17,6`, non-touch Liquid Retina XDR) had an M5 Max, 18 CPU cores,
40 GPU cores and 128 GiB of unified memory. The standalone release
server ran on loopback under macOS 27.2.1.

Use DeepSeek V4.1 Flash-1214 with native MXFP4 experts and
**reasoning effort 75**. For [Chat Completions](../server.md#first-request), send
`"reasoning_effort": "high"` as a request field. Eremite’s
[V4.1 renderer](../../server/src/chat/deepseek.rs) inserts the numeric
effort once, before the first user message, following
[DeepSeek’s encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/encoding.py).
The effort line ends in two newlines. Leave the prompt text unchanged
and supply no extra system message. Use a 1,048,576-token context.

## Prompt selection

Use one Rust implementation task and two unmodified prompts from
[NVIDIA SPEED-Bench v1.1](https://huggingface.co/datasets/nvidia/SPEED-Bench).
Eremite uses its own timing method for all three tasks. These rates
are separate from NVIDIA’s benchmark scores.

| Order | Task | Source |
| ---: | --- | --- |
| 1 | Implement copy-on-write KV pages in Rust | [Eremite source](#long-rust-tasks) |
| 2 | Explain ICQ’s role in instant messaging from supplied passages | `qualitative` question `ddc4b91449a847c2bb855a38dc2a1433` |
| 3 | Fill and explain 56 missing lines in a Python quantization module using repository context | `throughput_8k` question `2024e308d7985e7e9ff0e664ec445824` |

The 8K label describes an input bucket. Record the actual token count
after each model applies its chat template. Send each case as a single
user message without tools. The harness does not execute generated code.

### Long Rust tasks

The comparison used the 35,838-byte copy-on-write task. The lookup
task is an alternative for future runs. Keep identical prompt bytes
across budgets, modes and models.

Prepare the prompt in memory from one checkout. Keep the signatures,
comments, helpers and tests. Replace only the listed bodies with
`todo!()` on its own indented line. Start with the instruction below,
then a blank line. Prefix each file with `// ` and its repository-relative
path on one line. Preserve the final newline and separate files with a
blank line. Record the exact inputs used for each comparison.

**Copy-on-write KV pages** uses [kv_pages.rs](../../core/src/engine/kv_pages.rs).
Remove the bodies of `kv_page_table_needs_sync`, `kv_page_table_prepare_write`,
`kv_page_table_reset_writable`, `kv_page_table_fork` and
`kv_page_table_fork_delta_bytes`.

> Complete the five missing Rust functions in the KV page table. Share full prefix pages, copy a partial tail, and detach shared pages before writes. Handle reset and allocation failure without leaking pages or losing valid data. Account for the extra memory needed to fork. Return only the five complete functions in source order. Preserve the signatures and existing safety contracts.

**Speculative lookup and rejection** uses [lookup.rs](../../core/src/engine/lookup.rs)
followed by [draft_choice.rs](../../core/src/engine/draft_choice.rs).
Remove the bodies of `ContextLookup::{append, lookup_match, propose, propose_for_pass, record_verification}`
and `LookupWindow::{limit, record}`.

> Complete the seven missing Rust methods across these two modules. Maintain both suffix indexes, bound the search, and never match across a media marker. Prefer the longest match, then the longest continuation, then the most recent source. Grow the verification window on an uninterrupted match and reset it after rejection. Return the seven complete methods in source order and two regression tests for a rejected continuation and a media boundary. Keep the public API unchanged.

## Method

Use one fresh server per model, [budget](../server.md#memory) and mode.
Send requests one at a time in [prompt order](#prompt-selection).
Start with Rust and an empty expert cache. The next two requests can
reuse experts. Record cached prompt tokens separately. There was no
warmup. The OS file cache was purged once before the first server start.

| Mode | `draft` | `lookup` |
| --- | ---: | --- |
| Plain | 0 | `"off"` |
| Draft only | 5 | `"off"` |
| Draft and lookup | 5 | 15 |

Run DeepSeek in table order at 100 GiB and reverse order at 80 GiB.
For both limits use a 2 GiB reserve with the memory guard enabled
and disk state off. A budget limits the model, including cached experts,
workspace and session state. The process also uses memory outside this
limit. Sample `/v1/status` about twice a second. Report the median model
commitment and expert slots during decoding and the highest sampled
process footprint across the request. Flag DeepSeek requests whose
median falls more than 0.06 GiB below the limit. A smaller model may
already fit in full.

Send one streaming Chat Completions request at a time with usage
reporting. Set temperature and top-p to 1, top-k to 0 and seed to 42.
Leave min-p and presence penalty at 0 and repetition penalty at 1.
Stop at the model’s natural end or 4,096 generated tokens,
including reasoning. Report the actual length, reasoning count and
stop reason. An answer can finish early or reach the cap during reasoning.

Use [Eremite’s timing boundaries](../server.md#throughput). Take the
change in `totals.prefilled_tokens` and `totals.prefill_seconds` between
idle samples bracketing each request. Divide uncached tokens by those
seconds. For decode, divide emitted tokens by elapsed time between the
worker’s prefill completion and generation end messages, timed to 1 ms.
Track draft and lookup proposals separately.

Use the same request’s cumulative generated-token counter for the
sampled high. The first progress check was scheduled 15 seconds after
request start and subsequent checks 40 seconds apart. The retained
timestamps are rounded to whole seconds. Divide each token increase
by the elapsed time between consecutive decode samples (40 or 41 seconds).
Use the largest rate when there are at least two such intervals.
Omit partial intervals at the start and end. For example, the Rust
request at 100 GiB with both features went from 1,353 tokens at 96 s
to 2,203 at 136 s, about 21.3 tokens/s.

## Correctness and limits

For each prompt, the generated token count, finish reason and separate
SHA-256 hashes of streamed reasoning and answer bytes matched across
modes and budgets. The programming tasks had empty answer streams, so
these results cannot establish code quality. There was one observation
per setting.

Use the separate `speculation` counters in `/v1/status`. The worker’s
summary combines both proposal sources. At 100 GiB with both enabled,
a check against draft alone flagged all three requests. The separate
status counts above are intact. The combined log counts for those
requests were not retained for a second check.

The [packed verification check](../../.agents/skills/eremite-checks/SKILL.md#checkpoints)
compares serial and verified logits and cache state after acceptance
or rejection. Recomputing a generated continuation by prefill can
round differently from retaining its incremental decode state.
