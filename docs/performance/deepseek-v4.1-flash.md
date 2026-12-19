# DeepSeek V4.1 Flash performance

Measured December 18, 2026 on DeepSeek V4.1 Flash-1214 with native
MXFP4 experts and **reasoning effort 75**. See the [setup](#setup) and
[measurement method](#method).

Each row covers one request. Plain disables drafting and lookup.
Draft allows up to five proposed tokens with lookup off.
Draft + lookup also allows up to 15 tokens copied from earlier context.

**Decode mean** covers the whole decode, including reasoning. **5 s high**
is the fastest [sampled interval](#five-second-samples) of about five seconds
within that request. A dash means no full interval was available.

The [model memory budget](../server.md#memory) sets an upper limit.
Eremite adjusts its expert cache to available RAM, so it may use less.

Model memory and expert slot medians cover decode. Peaks are the
highest samples during the whole request. The process footprint
includes server overhead.

[Expert reads](../server.md#throughput) cover target decoding and
verification. They exclude prefill, draft preparation and embedding reads.

**Draft acceptance** measures how often the target model kept tokens
from the draft head. **Lookup acceptance** covers tokens copied from
earlier context. Each rate divides tokens accepted by tokens offered
for verification from that source over the whole request. Candidates
discarded before verification do not count.

To calculate a source’s **share of output**, divide its accepted tokens
by all generated tokens, including reasoning.

| Workload | Prompt (tokens) | Reused (tokens) | Generated (tokens) | Reasoning (tokens) | End |
| --- | ---: | ---: | ---: | ---: | --- |
| Rust KV implementation | 9,670 | 0 | 4,096 | 4,096 | Limit |
| ICQ question | 642 | 28 | 322 | 242 | Natural stop |
| Python completion | 8,611 | 28 | 4,096 | 4,096 | Limit |

The reasoning count comes from the API. The Rust task asks for a
copy-on-write key/value (KV) cache. The Python task asks for 56 missing
lines in a quantization module. Only the ICQ question produced answer text.

## 100 GiB model budget

| Workload | Mode | Prefill (tokens/s) | Decode mean (tokens/s) | 5 s high (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| Rust KV implementation | Plain | 390.12 | 20.12 | 22.40 |
|  | Draft | 390.49 | 21.33 | 25.02 |
|  | Draft + lookup | 390.56 | 21.45 | 25.21 |
| ICQ question | Plain | 72.55 | 14.60 | 16.24 |
|  | Draft | 71.05 | 16.81 | 19.88 |
|  | Draft + lookup | 71.18 | 16.70 | 19.50 |
| Python completion | Plain | 435.96 | 17.55 | 20.51 |
|  | Draft | 434.32 | 21.81 | 30.15 |
|  | Draft + lookup | 448.39 | 21.07 | 27.71 |

| Workload | Mode | Model median (GiB) | Model peak (GiB) | Process peak (GiB) | Expert slots | Expert reads (MB/token) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rust KV implementation | Plain | 99.997 | 99.999 | 101.67 | 5,360 | 214.5 |
|  | Draft | 99.991 | 99.997 | 100.86 | 5,103 | 249.4 |
|  | Draft + lookup | 99.991 | 99.999 | 100.88 | 5,101 | 249.7 |
| ICQ question | Plain | 99.989 | 99.995 | 101.67 | 5,359 | 525.5 |
|  | Draft | 100.000 | 100.000 | 100.86 | 5,075 | 611.4 |
|  | Draft + lookup | 99.984 | 99.989 | 100.88 | 5,072 | 621.3 |
| Python completion | Plain | 99.993 | 99.998 | 101.18 | 5,358 | 306.1 |
|  | Draft | 99.987 | 99.994 | 100.86 | 5,055 | 362.0 |
|  | Draft + lookup | 99.989 | 99.997 | 100.62 | 5,055 | 372.2 |

| Workload | Mode | Draft acceptance | Lookup acceptance |
| --- | --- | ---: | ---: |
| Rust KV implementation | Draft | 78.8% (1,716 of 2,179 offered tokens) | Off |
|  | Draft + lookup | 78.7% (1,713 of 2,178 offered tokens) | 50.0% (2 of 4 offered tokens) |
| ICQ question | Draft | 71.8% (201 of 280 offered tokens) | Off |
|  | Draft + lookup | 72.3% (193 of 267 offered tokens) | 43.8% (7 of 16 offered tokens) |
| Python completion | Draft | 84.0% (2,533 of 3,014 offered tokens) | Off |
|  | Draft + lookup | 81.5% (1,946 of 2,387 offered tokens) | 75.3% (576 of 765 offered tokens) |

## 80 GiB model budget

| Workload | Mode | Prefill (tokens/s) | Decode mean (tokens/s) | 5 s high (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| Rust KV implementation | Plain | 371.20 | 18.22 | 20.49 |
|  | Draft | 368.38 | 18.64 | 22.46 |
|  | Draft + lookup | 368.75 | 18.88 | 22.71 |
| ICQ question | Plain | 54.27 | 13.23 | 14.92 |
|  | Draft | 62.20 | 14.16 | 17.02 |
|  | Draft + lookup | 62.28 | 14.11 | 16.26 |
| Python completion | Plain | 366.22 | 15.66 | 19.10 |
|  | Draft | 398.66 | 17.98 | 24.93 |
|  | Draft + lookup | 397.52 | 17.48 | 23.85 |

| Workload | Mode | Model median (GiB) | Model peak (GiB) | Process peak (GiB) | Expert slots | Expert reads (MB/token) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rust KV implementation | Plain | 79.987 | 79.999 | 81.76 | 4,148 | 338.9 |
|  | Draft | 79.997 | 79.999 | 80.84 | 3,891 | 389.8 |
|  | Draft + lookup | 79.998 | 79.999 | 80.85 | 3,889 | 389.7 |
| ICQ question | Plain | 79.995 | 79.995 | 81.76 | 4,148 | 697.7 |
|  | Draft | 79.989 | 79.993 | 80.84 | 3,863 | 808.3 |
|  | Draft + lookup | 79.990 | 79.996 | 80.85 | 3,861 | 813.0 |
| Python completion | Plain | 79.998 | 80.000 | 80.90 | 4,147 | 467.6 |
|  | Draft | 79.994 | 79.997 | 80.86 | 3,842 | 553.9 |
|  | Draft + lookup | 79.995 | 79.997 | 80.49 | 3,843 | 569.6 |

| Workload | Mode | Draft acceptance | Lookup acceptance |
| --- | --- | ---: | ---: |
| Rust KV implementation | Draft | 81.3% (1,568 of 1,929 offered tokens) | Off |
|  | Draft + lookup | 81.3% (1,558 of 1,916 offered tokens) | 50.0% (2 of 4 offered tokens) |
| ICQ question | Draft | 73.7% (199 of 270 offered tokens) | Off |
|  | Draft + lookup | 75.2% (191 of 254 offered tokens) | 43.8% (7 of 16 offered tokens) |
| Python completion | Draft | 87.0% (2,445 of 2,810 offered tokens) | Off |
|  | Draft + lookup | 85.2% (1,840 of 2,160 offered tokens) | 74.4% (582 of 782 offered tokens) |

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
warmup. Testing started at 80 GiB. A file cache purge preceded
each original 100 GiB server start and the plain Python repeat.

| Mode | `draft` | `lookup` |
| --- | ---: | --- |
| Plain | 0 | `"off"` |
| Draft only | 5 | `"off"` |
| Draft and lookup | 5 | 15 |

Run DeepSeek in table order at 100 GiB and reverse order at 80 GiB.
Both budgets used a 2 GiB system reserve with disk state off. Server
overhead can put the process footprint above the model budget.

For this comparison, we repeated requests whose median model memory
during decode fell more than 0.06 GiB below budget. At 100 GiB this
affected plain Python and all three requests with draft and lookup.
We replayed Rust and ICQ before plain Python to preserve cache reuse
and kept their original plain timings.

Send one streaming Chat Completions request at a time with usage
reporting. Set temperature and top-p to 1, top-k to 0 and seed to 42.
Leave min-p and presence penalty at 0 and repetition penalty at 1.
Stop at the model’s natural end or 4,096 generated tokens,
including reasoning. Report the actual length, reasoning count and
stop reason. An answer can finish early or reach the cap during reasoning.

These runs used the change in `totals.prefilled_tokens` and
`totals.prefill_seconds` between idle samples bracketing each request.
Decode time came from the worker’s prefill completion and generation end
messages, timed to 1 ms. For new runs use the same
[timing boundaries](../server.md#throughput) directly from `timing`.

For each request, take the changes in the `speculation` counters from
`/v1/status`. Pair `draft_accepted` with `draft_offered` and
`lookup_accepted` with `lookup_offered`. A single verification pass
can check several tokens. If a source offers no tokens, its acceptance
rate is undefined.

### Five-second samples

The December 18 runs polled status about twice a second. For each
decode sample, take the nearest earlier sample at least five seconds
back in the same request. Discard intervals longer than 5.7 seconds.
Divide the increase in generated tokens by the actual elapsed time
between the midpoints of the two polls. Keep the highest rate.
The sampled intervals omit the edges of the decode, so a short reply
can have a sampled high below its full-request mean.

## Correctness and limits

For each prompt, the generated token count, finish reason and separate
SHA-256 hashes of streamed reasoning and answer bytes matched across
modes and budgets. The programming tasks produced no final answers, so
these results cannot establish code quality. Each row reports one
request, which limits conclusions about repeatability.

For these runs, we checked the total accepted tokens and verification
passes across both sources against the worker’s summary for each request.

The [packed verification check](../../.agents/skills/eremite-checks/SKILL.md#checkpoints)
compares serial and verified logits and cache state after acceptance
or rejection. Recomputing a generated continuation by prefill can
round differently from retaining its incremental decode state.
